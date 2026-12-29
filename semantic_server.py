"""Semantic prompt resolver behind an OpenAI-compatible chat server on this computer or in the private network.

The server owns the tokenizer, the chat template, sampling and memory. It returns text only, so the token-level draws of
:mod:`krea2_semantic_expand` are not possible. Category names come from lists instead: one request asks for several names
and the semantic seed selects from the list. Script inserts use the requests of :mod:`semantic_prompt`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import http.client
import ipaddress
import json
import logging
import re
import socket
import threading
import time
from typing import Any
import unicodedata
from urllib.parse import urlsplit

from . import krea2_semantic_expand as exp
from .semantic_lm import MEMBER_QUESTION, _CheckCache, joined_system

logger = logging.getLogger(__name__)

SOCKET_TYPE = "LANGUAGE_MODEL_SERVER"
REASONING = ("off", "server default")
CONNECT_SECONDS = 10
ANSWER_SECONDS = 900
NAMES_VERSION = "server-names-v1"
NAME_ATTEMPTS = 3
MAX_NAME_WORDS = 8
_MAX_SEED = 0x7FFFFFFF  # some servers read the seed as a signed 32-bit number

NAMES_SYSTEM = ("You list specific kinds of a subject for an image or video prompt. Answer with names only, one name on each "
                "line, in the language of the subject. No numbers, descriptions, sentences or other text.")
NAMES_REQUEST = ("Prompt: {scene}\n\nSubject: {phrase}\nList {count} different specific kinds of the subject that fit this "
                 "prompt. Every name must be more specific than the subject itself. Mix common and less common kinds.")

_NAMES = _CheckCache(512)
exp._CLEAR_HOOKS.append(_NAMES.clear)


class ServerError(ValueError):
    """The language model server cannot be used as it is configured."""


@dataclass(frozen=True)
class Server:
    """Connection settings. The value on the node socket holds no open connection."""

    url: str
    model: str = ""
    reasoning: str = "off"
    max_tokens: int = 2048


def normalize_url(value: str) -> str:
    """The API base URL. Prompts can be private, so only this computer and private addresses are allowed."""
    raw = value.strip().rstrip("/")
    parsed = urlsplit(raw if "://" in raw else f"http://{raw}")
    try:
        host, port = parsed.hostname, parsed.port
    except ValueError as error:
        raise ServerError(f"Language model server: {value!r} has no valid port.") from error
    if parsed.scheme not in ("http", "https") or not host or parsed.username or parsed.query or parsed.fragment:
        raise ServerError("Language model server: enter an address such as http://127.0.0.1:8081/v1.")
    if host != "localhost":
        try:
            address = ipaddress.ip_address(host)
            address = getattr(address, "ipv4_mapped", None) or address
        except ValueError:
            address = None
        if address is None or not (address.is_loopback or address.is_private) or address.is_unspecified or address.is_link_local:
            raise ServerError(f"Language model server: {host} is not allowed. Use localhost or the IP address of a computer in "
                              "your private network.")
    path = parsed.path.rstrip("/").removesuffix("/chat/completions") or "/v1"
    authority = f"[{host}]" if ":" in host else host
    return f"{parsed.scheme}://{authority}{f':{port}' if port else ''}{path}"


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _exchange(connection, method, path, body, box):
    try:
        connection.connect()
        if box.get("stop"):
            return
        connection.sock.settimeout(ANSWER_SECONDS if body else CONNECT_SECONDS)
        connection.request(method, path, body=body, headers={"Accept": "application/json", "Content-Type": "application/json"})
        response = connection.getresponse()
        box["status"], box["raw"] = response.status, response.read()
    except (OSError, http.client.HTTPException, AttributeError, ValueError) as error:  # the last two after an interrupt
        box["error"] = error


def request_json(url: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
    """``(status, JSON)``. The request runs in a thread, so that a ComfyUI interrupt ends the wait at once."""
    parsed = urlsplit(url)
    kind = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    connection = kind(parsed.hostname, parsed.port, timeout=CONNECT_SECONDS)
    box: dict[str, Any] = {}
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    thread = threading.Thread(target=_exchange, daemon=True,
                              args=(connection, "GET" if payload is None else "POST", parsed.path + path, body, box))
    thread.start()
    try:
        while thread.is_alive():
            thread.join(0.1)
            exp._check_interrupt()
    finally:
        box["stop"] = True
        # Closing the connection also tells the server to stop an answer that nobody reads.
        if thread.is_alive() and connection.sock is not None:
            try:
                connection.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        connection.close()
    if "error" in box:
        raise ServerError(f"Language model server: no answer from {url} ({box['error'] or type(box['error']).__name__}). Start the "
                          "server, or correct base_url.") from box["error"]
    try:
        return box["status"], json.loads(box["raw"].decode("utf-8"))
    except ValueError:
        return box["status"], None


def _error_text(status: int, data: Any) -> str:
    error = data.get("error") if isinstance(data, dict) else None
    message = error.get("message") if isinstance(error, dict) else error
    return f"HTTP {status}" + (f": {str(message)[:300]}" if message else "")


def strip_reasoning(text: str) -> str:
    """The answer behind a reasoning block. A chat template can open the block, so the first tag may be missing."""
    _, closing, answer = text.partition("</think>")
    if closing:
        return answer.strip()
    return "" if text.lstrip().startswith("<think>") else text.strip()


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------

def clean_name(line: str, phrase: str) -> str:
    """One line of a list as a name, or an empty string."""
    name = exp._named(unicodedata.normalize("NFC", line))
    name = re.split(r"\s+[-\u2013\u2014]\s+|:\s|\s\(", name)[0]  # a description behind the name
    name = name.replace("*", "").strip().strip('"\u201c\u201d').rstrip(".,;").strip()
    key = exp._norm_words(name)
    if (not key or key == exp._norm_words(phrase) or key in exp._NO_ANSWERS or name.endswith(":")
            or len(name.split()) > MAX_NAME_WORDS or not any(c.isalpha() for c in name)
            or re.search(r"[\[\]<>{}|]", name) or not exp._usable_text(name)):
        return ""
    return name


class ServerResolver:
    """The server as the marker pipeline of :mod:`semantic_prompt` sees it. The object belongs to one run."""

    clip = None  # no ComfyUI model stands behind the answers
    device = "server"
    system_prompt = ""

    def __init__(self, server: Server):
        self.server = server
        self.url = normalize_url(server.url)
        self.model = server.model.strip() or self._only_model()
        self._reasoning_field = server.reasoning == "off"
        self.requests = 0

    def _only_model(self) -> str:
        status, data = request_json(self.url, "/models")
        entries = data.get("data") if isinstance(data, dict) else None
        names = [str(e["id"]) for e in entries or () if isinstance(e, dict) and e.get("id")]
        if status != 200 or not names:
            raise ServerError(f"Language model server: {self.url}/models names no model ({_error_text(status, data)}). Enter the "
                              "name of the model in 'model'.")
        if len(names) > 1:
            raise ServerError(f"Language model server: {self.url} offers several models. Enter one of them in 'model': "
                              + ", ".join(names[:20]))
        return names[0]

    def chat(self, system: str, user: str, seed: int, **options) -> tuple[str, bool]:
        """``(answer, complete)`` of one request. Sampling settings that are not in ``options`` stay those of the server."""
        exp._check_interrupt()
        payload = {"model": self.model, "stream": False, "max_tokens": self.server.max_tokens, "seed": seed & _MAX_SEED,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], **options}
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if self._reasoning_field else {}
        status, data = request_json(self.url, "/chat/completions", {**payload, **extra})
        if extra and status in (400, 422):
            # The field is a common extension and not part of the OpenAI API. Strict servers refuse it.
            retry_status, retry_data = request_json(self.url, "/chat/completions", payload)
            if retry_status == 200:
                self._reasoning_field = False
                logger.warning("Language model server %s does not accept enable_thinking. Reasoning follows the server's own "
                               "settings.", self.url)
                status, data = retry_status, retry_data
        self.requests += 1
        try:
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
        except (TypeError, KeyError, IndexError, AttributeError):
            raise ServerError(f"Language model server {self.url} gave no answer ({_error_text(status, data)}).") from None
        complete = choice.get("finish_reason") != "length"
        answer = strip_reasoning(content)
        if not answer and not complete:
            raise ServerError(f"Language model server {self.url}: the model used all {self.server.max_tokens} tokens before it "
                              "answered. Turn reasoning off on the server, or raise max_tokens.")
        return answer, complete

    # -- interface shared with semantic_lm.Resolver --------------------------

    def refuse_control_text(self, text: str) -> None:
        if "<|" in text:
            raise ValueError("Semantic prompt: the text contains control tokens of a language model (<|).")

    def frame(self, system: str) -> tuple[str, str]:
        return joined_system(self.system_prompt, system), ""

    def identity(self, prefix: str, suffix: str) -> exp.ModelIdentity:
        return exp.ModelIdentity(te_class="server", te_precision="", execution_dtype="", tokenizer_metadata={},
                                 tokenizer_options={"url": self.url, "reasoning": self.server.reasoning,
                                                    "max_tokens": self.server.max_tokens},
                                 template=prefix + suffix, patch_in_memory_key=self.model)

    def script_writer(self, head: str, tail: str, identity, scene: str):
        def write(rows, settings):
            answers = []
            for request, _phrase, slot, sample in rows:
                text, complete = self.chat(head, request, sample + slot)
                line = next((s.strip() for s in text.splitlines() if s.strip()), "")
                # Only the last line of an answer can be cut.
                cut = not complete and len(text.splitlines()) < 2
                answers.append({"text": exp.UNFINISHED if cut or not line else line})
            return answers

        return write

    def describe(self, text: str = "") -> dict[str, Any]:
        return {"engine": "server", "model": self.model, "url": self.url, "requests": self.requests,
                "reasoning": "off requested" if self._reasoning_field else "server default"}

    # -- category names ------------------------------------------------------

    def _names(self, scene: str, phrase: str, count: int, needed: int, seed: int, without=()) -> tuple[list[str], bool, int]:
        """``(names, cache hit, requests)``: up to ``count`` different names, and at least ``needed`` if the model has them."""
        system, _ = self.frame(NAMES_SYSTEM)
        key = exp._sha256_json((NAMES_VERSION, self.identity(system, NAMES_REQUEST).memory_fields(), scene, phrase, count,
                                needed, seed, list(without)))
        found = _NAMES.get(key)
        if found is not None:
            return list(found), True, 0
        names: dict[str, str] = {}
        known = {exp._norm_words(n) for n in without}
        for attempt in range(NAME_ATTEMPTS):
            request = NAMES_REQUEST.format(scene=scene, phrase=phrase, count=count)
            listed = [*without, *names.values()]
            if listed:
                request += "\nDo not list: " + ", ".join(listed)
            answer, complete = self.chat(system, request, exp.retry_draw_seed(seed, attempt) if attempt else seed)
            lines = answer.splitlines()
            for line in lines if complete else lines[:-1]:
                name = clean_name(line, phrase)
                if name and exp._norm_words(name) not in known:
                    names.setdefault(exp._norm_words(name), name)
            if len(names) >= needed:
                break
        result = list(names.values())[:count]
        if len(result) >= needed:
            _NAMES.put(key, tuple(result))
        return result, False, attempt + 1

    def _belongs(self, phrase: str, name: str) -> bool:
        key = exp._sha256_json((NAMES_VERSION, "member", self.identity("", MEMBER_QUESTION).memory_fields(), phrase, name))
        found = _NAMES.get(key)
        if found is None:
            answer, _ = self.chat("Answer the question.", MEMBER_QUESTION.format(subject=phrase, answer=name), 0, temperature=0)
            found = not re.match(r"\W*no\b", answer, re.I)
            _NAMES.put(key, found)
        return found

    def resolve_names(self, scene: str, markers, cfg: exp.ExpandConfig) -> exp.ExpansionReport:
        """A name for each category marker. Markers with the same phrase share a list and take different names."""
        same: dict[str, list] = {}
        for m in markers:
            same.setdefault(exp._norm_words(m.phrase), []).append(m)
        block, _ = exp.block_address(cfg.semantic_seed, cfg.pool_mode, cfg.pool_size)
        fresh = cfg.pool_mode == "direct" or cfg.pool_mode == "anchored" and cfg.semantic_seed >= cfg.pool_size
        entries: dict[int, exp.ExpansionEntry] = {}
        warnings: list[str] = []
        for group in same.values():
            phrase, started = group[0].phrase, time.perf_counter()
            count = max(cfg.pool_size, 2 * len(group))
            pool_seed = exp.block_draw_seed(cfg.draw_seed, block)
            if fresh:
                # The first names of a list are the usual ones. A longer list and a choice by the seed go beyond them.
                before, hit, asked = ([], True, 0) if cfg.pool_mode == "direct" else self._names(
                    scene, phrase, count, len(group), pool_seed)
                names, hit_fresh, more = self._names(scene, phrase, 2 * count, len(group),
                                                     exp.single_draw_seed(cfg.draw_seed, cfg.semantic_seed), before)
                hit, asked = hit and hit_fresh, asked + more
                names = names or before
            else:
                names, hit, asked = self._names(scene, phrase, count, len(group), pool_seed)
            seconds = time.perf_counter() - started
            free = list(names)
            for m in group:
                if fresh:
                    digest = hashlib.sha256(f"{cfg.draw_seed}|{cfg.semantic_seed}|{m.index}".encode()).digest()
                    slot = int.from_bytes(digest[:8], "big") % max(len(names), 1)
                else:
                    slot = exp.marker_slot(cfg.semantic_seed, cfg.pool_mode, cfg.pool_size, m.index, len(markers))
                order = [names[(slot + k) % len(names)] for k in range(len(names))]
                order = [n for n in order if n in free] or order
                name, refused = (order[0] if order else ""), 0
                if cfg.member_check and order:
                    tries = order[: cfg.member_check_retries + 1]
                    name = next((n for n in tries if self._belongs(m.phrase, n)), "")
                    refused = tries.index(name) if name else len(tries)
                    if not name:
                        name = order[0]
                        warnings.append(f"marker {m.index} ({m.phrase!r}): no name passed the member check; kept {name!r}")
                        logger.warning("Semantic Prompt: %s", warnings[-1])
                if name in free:
                    free.remove(name)
                entries[m.index] = exp.ExpansionEntry(
                    index=m.index, phrase=m.phrase, block_id=block, slot=slot, answer=name, raw_answer=name, answer_ids=(),
                    falls_back=not name, duplicate_rejected=False, attempts=asked, cache_hit=hit, seconds=seconds,
                    phrase_span=(m.start, m.end), candidate_span=(0, 0), member_rejected=refused,
                    member_check_exhausted=bool(refused) and refused == len(tries),
                    attempt_log=({"method": "list", "result": "used" if name else "no_answer", "answer": name,
                                  "listed": len(names)},))
                seconds = 0.0
        ordered = tuple(entries[m.index] for m in markers)
        return exp.ExpansionReport(
            enabled=True, bypassed_reason=None, original_prompt=scene, expanded_text="", token_spliced=False, entries=ordered,
            warnings=tuple(warnings), cache_hits=sum(e.cache_hit for e in ordered),
            total_candidate_seconds=sum(e.seconds for e in ordered), pool_mode=cfg.pool_mode, semantic_seed=cfg.semantic_seed,
            reject_duplicates=True, member_check=cfg.member_check)
