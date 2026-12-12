"""Every ASAG float widget declares a rounding grid.

The ComfyUI frontend applies a float widget's increment, decrement and drag
as ``value +/- step`` and snaps the result only when the input spec declares
``round``. Without it, repeated steps of 0.05 accumulate binary rounding error
(for example 0.9999999999999999 in place of 1.0), and the exact-equality
gates of the guidance (identity projection, neutral strengths, the ``-1``
inherit sentinel) then disagree with the value the widget displays.
"""
from __future__ import annotations

import ast
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _float_specs():
    tree = ast.parse((ROOT / "asag_nodes.py").read_text())
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Tuple) and len(node.elts) == 2
                and isinstance(node.elts[0], ast.Constant) and node.elts[0].value == "FLOAT"
                and isinstance(node.elts[1], ast.Dict)):
            continue
        spec = {k.value: v for k, v in zip(node.elts[1].keys, node.elts[1].values, strict=True)
                if isinstance(k, ast.Constant)}
        yield node.lineno, spec


def test_every_float_widget_declares_a_compatible_round():
    specs = list(_float_specs())
    assert specs
    for line, spec in specs:
        assert "step" in spec and "round" in spec, f"asag_nodes.py:{line} FLOAT lacks step or round"
        step = Decimal(repr(ast.literal_eval(spec["step"])))
        grid = Decimal(repr(ast.literal_eval(spec["round"])))
        assert 0 < grid <= step and step % grid == 0, f"asag_nodes.py:{line} round must divide step"
        for key in ("default", "min"):
            if key in spec:
                try:
                    value = Decimal(repr(ast.literal_eval(spec[key])))
                except ValueError:
                    continue  # computed bound
                assert value % grid == 0, f"asag_nodes.py:{line} {key} is off the round grid"
