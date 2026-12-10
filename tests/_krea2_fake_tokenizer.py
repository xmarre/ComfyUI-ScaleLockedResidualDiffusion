"""A small byte-level BPE-like tokenizer with the Krea 2 chat template (tests only, no ComfyUI).

Word pieces carry their leading space (``Ġword``), as Qwen's byte-level tokenizer does, so target
spans are checked against real whole-token boundaries. The tokenizer receives the text after
ComfyUI's escape round trip and NFC normalization, like the real Krea 2 tokenizer.
"""
from __future__ import annotations

import re
import unicodedata

SPECIAL = {"<|im_start|>": 151644, "<|im_end|>": 151645}
TEMPLATE = "<|im_start|>system\nDescribe the image.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
_PIECE = re.compile(r" ?[^\W\d_]+| ?\d| ?_+| ?[^\w\s]| ?\s|\s")
_FIXED = {"user": 872, "\n": 198}


def _byte_alphabet():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_ALPHABET = _byte_alphabet()


class _Content:
    def __init__(self, content):
        self.content = content


class FakeHF:
    def __init__(self):
        self.added_tokens_decoder = {v: _Content(k) for k, v in SPECIAL.items()}
        self.vocab, self.pieces = {}, {}
        for text, token_id in _FIXED.items():
            self._add(text, token_id)

    def _add(self, text, token_id=None):
        piece = "".join(_ALPHABET[b] for b in text.encode("utf-8"))
        if piece not in self.vocab:
            token_id = token_id if token_id is not None else 1000 + len(self.vocab)
            self.vocab[piece] = token_id
            self.pieces[token_id] = piece
        return self.vocab[piece]

    def convert_ids_to_tokens(self, ids):
        return [self.pieces.get(i) for i in ids]

    def encode(self, text):
        return [self._add(p) for p in _PIECE.findall(text)]


class _Inner:
    def __init__(self):
        self.tokenizer = FakeHF()


class FakeKrea2Tokenizer:
    llama_template = TEMPLATE

    def __init__(self):
        self.qwen3vl_4b = _Inner()

    def tokenize_with_weights(self, text):
        text = text.replace("\\)", "\0\1").replace("\\(", "\0\2").replace("\0\1", ")").replace("\0\2", "(")
        full = TEMPLATE.replace("{}", unicodedata.normalize("NFC", text))
        ids = []
        for part in re.split(r"(<\|im_start\|>|<\|im_end\|>)", full):
            if part in SPECIAL:
                ids.append(SPECIAL[part])
            elif part:
                ids.extend(self.qwen3vl_4b.tokenizer.encode(part))
        return {"qwen3vl_4b": [[(i, 1.0) for i in ids]]}
