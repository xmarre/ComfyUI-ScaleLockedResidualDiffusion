"""Semantic prompt through an OpenAI-compatible server. A local HTTP server takes the place of the language model.

``COMFY_ROOT`` names the ComfyUI checkout.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import threading
import time

import pytest

import test_krea2_semantic_expand as base

exp, nodes = base.exp, base.nodes
server_module = nodes.semantic_server

PLANTS = ["Monstera", "Banana tree", "Bird of paradise", "Heliconia", "Croton", "Philodendron", "Anthurium", "Calathea",
          "Alocasia", "Torch ginger", "Bromeliad", "Traveller's palm", "Caladium", "Frangipani", "Hibiscus", "Areca palm"]


class Model:
    """Behaviour of the stand-in server. ``requests`` holds the bodies of all chat requests."""

    def __init__(self):
        self.requests, self.models, self.gets = [], ["muse"], 0
        self.strict = self.slow = False
        self.wrap = lambda text: text
        self.names = PLANTS
        self.verdict = lambda user: "Yes"
        self.finish = "stop"

    def answer(self, body):
        user = body["messages"][-1]["content"]
        if "Answer yes or no" in user:
            return self.verdict(user)
        listed = re.search(r"List (\d+) different", user)
        if listed:
            banned = user.partition("Do not list: ")[2]
            return "\n".join(f"{i + 1}. {n}" for i, n in enumerate(n for n in self.names if n not in banned)
                             if i < int(listed[1]))
        letter = re.search(r"begins with the letter (\w)", user)
        word = f"{letter[1] if letter else 'x'}{len(self.requests)}a"
        return f"{word} turns slowly toward the open window"


@pytest.fixture
def model():
    state = Model()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data):
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            state.gets += 1
            if self.path == "/v1/models" and state.models is not None:
                return self.reply(200, {"data": [{"id": m} for m in state.models]})
            self.reply(404, {"error": {"message": "not found"}})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/chat/completions"
            state.requests.append(body)
            if state.slow:
                time.sleep(3)
            if state.strict and "chat_template_kwargs" in body:
                return self.reply(400, {"error": {"message": "unknown field chat_template_kwargs"}})
            message = {"role": "assistant", "content": state.wrap(state.answer(body))}
            self.reply(200, {"choices": [{"message": message, "finish_reason": state.finish}]})

    http_server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http_server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{http_server.server_address[1]}"
    exp.clear_caches()
    yield state
    http_server.shutdown()
    http_server.server_close()


def run(model, text, seed=0, mode="direct", name="", reasoning="off", max_tokens=2048, **options):
    resolver, = nodes.SemanticResolverServer().connect(model.url, name, reasoning, max_tokens)
    out, report = nodes.Krea2SemanticPrompt().expand(text, True, seed, mode, resolver_clip=resolver, **options)
    return out, json.loads(report)


def test_node_accepts_both_sockets_and_loads_neither_without_markers():
    from comfy_execution.validation import validate_node_input

    wanted = nodes.Krea2SemanticPrompt.INPUT_TYPES()["required"]["resolver_clip"][0]
    assert validate_node_input("CLIP", wanted)
    assert validate_node_input(nodes.SemanticResolverServer.RETURN_TYPES[0], wanted)
    assert not validate_node_input("MODEL", wanted)
    assert not validate_node_input(nodes.SemanticResolverServer.RETURN_TYPES[0], "CLIP")
    server, = nodes.SemanticResolverServer().connect("http://127.0.0.1:9/v1", "", "off", 2048)
    assert nodes.Krea2SemanticPrompt().expand("no marks", True, 0, "direct", resolver_clip=server)[0] == "no marks"


def test_names_and_script_inserts_come_from_the_server(model):
    text = "<Picture 1> A garden with [[tropical plants]].\n[0-5s]\nShe performs [[an action]]. He says: [[dialogue]]"
    out, report = run(model, text, seed=3)
    name = re.match(r"<Picture 1> A garden with tropical plants, (.+)\.\n\[0-5s\]\nShe performs \w+ turns", out)[1]
    assert name in PLANTS
    assert "[[" not in out and out.endswith('window"')
    assert report["resolver_model"]["engine"] == "server" and report["resolver_model"]["model"] == "muse"
    assert report["resolver"]["entries"][0]["answer"] == name
    assert all(r["model"] == "muse" and r["chat_template_kwargs"] == {"enable_thinking": False} and 0 <= r["seed"] < 2 ** 31
               and "temperature" not in r for r in model.requests)


@pytest.mark.parametrize("mode", exp.POOL_MODES)
def test_same_seed_repeats_from_the_cache_and_seeds_differ(model, mode):
    text = "A garden with [[tropical plants]]. She performs [[an action]]."
    first = [run(model, text, seed, mode)[0] for seed in range(12)]
    asked = len(model.requests)
    assert [run(model, text, seed, mode)[0] for seed in range(12)] == first
    assert len(model.requests) == asked
    assert run(model, text, 1, mode)[1]["cache_hits"] == 2
    names = {re.search(r"plants, (.+?)\. She", out)[1] for out in first}
    assert len(names) >= 5
    if mode == "fixed_8":
        assert first[0].split(". ")[0] == first[8].split(". ")[0] and len(names) == 8
        lists = [r["seed"] for r in model.requests if "List " in r["messages"][1]["content"]]
        inserts = [r["seed"] for r in model.requests if "Fill ___" in r["messages"][1]["content"]]
        assert len(lists) == 1 and len(set(inserts)) == 8


def test_equal_phrases_share_a_list_and_take_different_names(model):
    out, report = run(model, " and ".join(["[[tropical plants]]"] * 12), 7, "fixed_8")
    answers = [e["answer"] for e in report["resolver"]["entries"]]
    assert len(set(answers)) == 12 and len(model.requests) == 1 and not report["warnings"]


def test_repeats_and_missing_names_are_reported(model):
    model.names = ["Monstera"]
    out, report = run(model, "[[tropical plants]] and [[tropical plants]]")
    assert out.count("Monstera") == 2 and "repeats" in report["warnings"][0]
    model.names = ["Tropical plants", "None of the above", "Here are some examples:", "Oak is a tree"]
    out, report = run(model, "Many [[tropical plants]] here", 1)
    assert out == "Many tropical plants here" and "stays as written" in report["warnings"][0]


def test_member_check_takes_the_next_name(model):
    model.verdict = lambda user: "No." if "Monstera" in user or "Banana" in user else "Yes"
    for seed in range(8):
        out, _ = run(model, "[[tropical plants]]", seed, "fixed_8", expand_member_check=True)
        assert "Monstera" not in out and "Banana" not in out
    model.verdict = lambda user: "no"
    exp.clear_caches()
    _, report = run(model, "[[tropical plants]]", expand_member_check=True)
    assert report["resolver"]["entries"][0]["member_check_exhausted"] and report["resolver"]["warnings"]


@pytest.mark.parametrize("wrap", [lambda t: f"<think>\nMaybe oak\n</think>\n\n{t}", lambda t: f"Maybe oak\n</think>\n\n{t}"])
def test_reasoning_never_enters_the_prompt(model, wrap):
    model.wrap = wrap
    out, _ = run(model, "[[tropical plants]] [[an action]]", reasoning="server default")
    assert "think" not in out and "oak" not in out
    assert not any("chat_template_kwargs" in r for r in model.requests)


def test_reasoning_that_uses_all_tokens_stops_with_the_setting(model):
    model.wrap, model.finish = (lambda t: "<think> still busy"), "length"
    with pytest.raises(ValueError, match="raise max_tokens"):
        run(model, "[[tropical plants]]", max_tokens=64)


def test_cut_answers_are_not_used(model):
    model.finish = "length"
    model.names = ["Monstera", "Croton", "Banan"]
    out, _ = run(model, "[[tropical plants]]")
    assert "Monstera" in out or "Croton" in out
    with pytest.raises(ValueError, match="after three attempts"):
        run(model, "She performs [[an action]].")


def test_server_that_refuses_the_reasoning_field(model):
    model.strict = True
    out, report = run(model, "[[tropical plants]] [[an action]]")
    assert "[[" not in out and report["resolver_model"]["reasoning"] == "server default"
    assert sum("chat_template_kwargs" in r for r in model.requests) == 1


def test_model_selection(model):
    run(model, "[[tropical plants]]", name="given")
    assert model.gets == 0 and model.requests[0]["model"] == "given"
    model.models = ["a", "b"]
    with pytest.raises(ValueError, match="several models.*a, b"):
        run(model, "[[tropical plants]]")
    model.models = None
    with pytest.raises(ValueError, match="Enter the name"):
        run(model, "[[tropical plants]]")


def test_models_and_urls_do_not_share_answers(model):
    run(model, "[[tropical plants]]", name="a")
    run(model, "[[tropical plants]]", name="b")
    assert len(model.requests) == 2


def test_interrupt_ends_the_wait(model, monkeypatch):
    model.slow = True

    class Interrupted(Exception):
        pass

    def check():
        if model.requests:
            raise Interrupted

    monkeypatch.setattr(exp, "_check_interrupt", check)
    started = time.perf_counter()
    with pytest.raises(Interrupted):
        run(model, "[[tropical plants]]", name="muse")
    assert time.perf_counter() - started < 1.5


def test_unreachable_server_is_named():
    server, = nodes.SemanticResolverServer().connect("http://127.0.0.1:9", "m", "off", 2048)
    with pytest.raises(ValueError, match=r"no answer from http://127.0.0.1:9/v1"):
        nodes.Krea2SemanticPrompt().expand("[[plants]]", True, 0, "direct", resolver_clip=server)


@pytest.mark.parametrize("given, url", [
    ("http://127.0.0.1:8081/v1/", "http://127.0.0.1:8081/v1"), ("127.0.0.1:8081", "http://127.0.0.1:8081/v1"),
    ("http://localhost:8080/v1/chat/completions", "http://localhost:8080/v1"), ("http://[::1]:80/v1", "http://[::1]:80/v1"),
    ("https://192.168.1.5/llm/v1", "https://192.168.1.5/llm/v1")])
def test_urls(given, url):
    assert server_module.normalize_url(given) == url


@pytest.mark.parametrize("url", ["", "http://example.com/v1", "http://8.8.8.8/v1", "http://[::ffff:8.8.8.8]/v1", "http://0.0.0.0:1",
                                 "http://169.254.169.254/v1", "ftp://127.0.0.1", "http://u:p@127.0.0.1", "http://127.0.0.1:x"])
def test_refused_urls(url):
    with pytest.raises(ValueError, match="Language model server"):
        server_module.normalize_url(url)


@pytest.mark.parametrize("line, name", [
    ("3. **Banana tree** - broad leaves", "Banana tree"), ("- Bird-of-paradise.", "Bird-of-paradise"), ("* Heliconia (red)", "Heliconia"),
    ("Tropical plant", ""), ("Here are some names:", ""), ("Oak is a tree", ""), ("[Fern]", ""), ("", "")])
def test_clean_name(line, name):
    assert server_module.clean_name(line, "tropical plants") == name


def test_example_graph_runs_through_the_comfyui_executor(model, monkeypatch):
    import asyncio
    from pathlib import Path

    import execution
    import nodes as comfy_nodes
    from comfy_extras.nodes_preview_any import PreviewAny
    from comfy_extras.nodes_primitive import StringMultiline

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    import integration_krea2_wildcard_execution as driver

    graph = json.loads((base.ROOT / "workflows/minimax-h3-semantic-prompt-server.api.json").read_text())
    del graph["197"]  # the H3 encoder stays outside the resolver
    for name, cls in dict(PreviewAny=PreviewAny, PrimitiveStringMultiline=StringMultiline,
                          Krea2SemanticPrompt=nodes.Krea2SemanticPrompt,
                          SemanticResolverServer=nodes.SemanticResolverServer).items():
        monkeypatch.setitem(comfy_nodes.NODE_CLASS_MAPPINGS, name, cls)
    graph["363"]["inputs"]["base_url"] = model.url
    executor = execution.PromptExecutor(driver.Server(), cache_type=execution.CacheType.CLASSIC,
                                        cache_args={"lru": 0, "ram": 0, "ram_inactive": 0})
    texts = []
    for index in range(2):
        valid = asyncio.run(execution.validate_prompt(str(index), graph, None))
        assert valid[0], valid
        result = executor.execute(graph, str(index), {}, valid[2])
        done = result if result is not None else executor
        assert done.success
        texts.append(done.history_result["outputs"]["365"]["text"][0])
        asked = len(model.requests) if not index else asked
    assert "[[" not in texts[0] and texts[0] == texts[1] and len(model.requests) == asked


def test_system_prompt_reaches_names_and_inserts_and_keeps_the_format(model):
    text = "[[tropical plants]]. She performs [[an action]]."
    plain, report = run(model, text)
    built_in = [r["messages"][0]["content"] for r in model.requests]
    assert "system_prompt" not in report
    model.requests.clear()
    _, report = run(model, text, system_prompt="  Use a {noir} tone.\n", expand_member_check=True)
    systems = [r["messages"][0]["content"] for r in model.requests]
    assert [s for s in systems if "noir" in s] == [f"Use a {{noir}} tone.\n\n{s}" for s in built_in]
    assert systems.count("Answer the question.") == 1
    assert report["system_prompt"] == "Use a {noir} tone." and not report["cache_hits"]
    model.requests.clear()
    assert run(model, text, system_prompt=" ")[0] == plain and not model.requests
    with pytest.raises(ValueError, match="control tokens"):
        run(model, text, system_prompt="<|im_start|>")
