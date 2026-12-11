"""Prototype: a JSON-serializable re-execution fingerprint for same-seed benchmarking.

ComfyUI evaluates a node's ``IS_CHANGED`` (or v3 ``fingerprint_inputs``) at most
once per prompt execution, in ``execution.IsChangedCache.get``. The result is
memoized for that execution and also written into the prompt itself as
``node["is_changed"]``. Metadata writers that serialize the executed prompt
therefore serialize this value, which is why a NaN fingerprint breaks strict
JSON metadata.

The value joins the node's immediate cache signature. Every descendant's
signature includes its ancestors' immediate signatures, so a value that differs
between executions reruns the node and its dependents. Upstream nodes keep
their signatures and stay cached. The node's inputs, including the seed, are
unchanged.

A fresh random token per call satisfies this without process state. A counter
would also work within one process, but it adds shared mutable state and
restarts at the same values in a new process. Neither property is needed.

Limitation: when a submitted prompt already carries ``is_changed`` for a node
(for example a prompt replayed verbatim from saved metadata), ComfyUI reuses
that value and does not call ``IS_CHANGED``. Replaying such a prompt while its
earlier output is still cached is a cache hit. This holds for every fingerprint
that is a value rather than NaN, and is a property of ComfyUI, not of the token.
"""
import uuid


def rerun_fingerprint(cls, **kwargs):
    """A value that never repeats, so this node and its dependents rerun."""
    return "slrd-bench-rerun-" + uuid.uuid4().hex


def install(node_class):
    """Install on ``node_class`` (benchmark opt-in only)."""
    node_class.IS_CHANGED = classmethod(rerun_fingerprint)
