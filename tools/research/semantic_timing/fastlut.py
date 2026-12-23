"""Bit-identical accelerated CPU decode of fp8_scaled weights (table built by the original dequantizer)."""
import ctypes, os, torch
import comfy_kitchen.tensor.fp8 as fp8
_l = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libfastlut.so")); _l.lut16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
_orig = fp8.TensorCoreFP8Layout.dequantize.__func__; COUNT = [0, 0]
_CODES = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
_BUF = {}
def _buffer(shape, dtype):
    """Reuse the last decode buffer of this size unless something still references its storage."""
    key = (shape.numel(), dtype); hit = _BUF.get(key)
    if hit is not None and torch._C._storage_Use_Count(hit.untyped_storage()._cdata) == hit._base_uses: return hit.view(shape)
    t = torch.empty(shape.numel(), dtype=dtype); t._base_uses = torch._C._storage_Use_Count(t.untyped_storage()._cdata); _BUF[key] = t
    return t.view(shape)
_libc = ctypes.CDLL(None, use_errno=True)
for _f in ("mlock", "madvise"): getattr(_libc, _f).argtypes = [ctypes.c_void_p, ctypes.c_size_t] + ([ctypes.c_int] if _f == "madvise" else [])
_ORDER, _POS, _LOCKED = [], {}, set()
def _qdata(p):
    q = getattr(p, "_qdata", None); q = p.data if q is None else q
    return getattr(q, "_qdata", q)
def pin(model, blocks=14):
    """mlock the first blocks; the others are streamed by readahead in execution order (sequential disk reads)."""
    n = 0
    for i, block in enumerate(model.blocks):
        for p in block.parameters():
            q = _qdata(p)
            if i < blocks and q.numel() > 1 << 20:
                if _libc.mlock(q.data_ptr(), q.numel() * q.element_size()) == 0: _LOCKED.add(q.data_ptr()); n += q.numel()
    return n / 2**30
def _ahead(q, depth=6):
    ptr = q.data_ptr()
    if ptr not in _POS: _POS[ptr] = len(_ORDER); _ORDER.append((ptr, q.numel()))
    k = _POS[ptr]
    for j in range(k, k + depth):
        p, n = _ORDER[j % len(_ORDER)]
        if p not in _LOCKED: base = p & ~4095; _libc.madvise(base, n + p - base, 3)
def _deq(cls, q, p):
    if q.device.type != "cpu" or p.orig_dtype not in (torch.bfloat16, torch.float16) or not q.is_contiguous() or p.scale.numel() != 1:
        COUNT[1] += 1; return _orig(cls, q, p)
    COUNT[0] += 1; _ahead(q); lut = _orig(cls, _CODES, p); out = _buffer(q.shape, p.orig_dtype)
    _l.lut16(q.data_ptr(), out.data_ptr(), q.numel(), lut.data_ptr()); return out
def install(): fp8.TensorCoreFP8Layout.dequantize = classmethod(_deq)
if __name__ == "__main__":
    import time
    for dt in (torch.bfloat16, torch.float16):
        q = torch.randint(0, 255, (6144, 16385), dtype=torch.uint8).view(torch.float8_e4m3fn)
        p = fp8.TensorCoreFP8Layout.Params(scale=torch.tensor(3.17e-3), orig_dtype=dt, orig_shape=tuple(q.shape))
        a = _orig(fp8.TensorCoreFP8Layout, q, p); t = time.time(); b = _deq(fp8.TensorCoreFP8Layout, q, p)
        print(dt, "identical", torch.equal(a.view(torch.int16), b.view(torch.int16)), round((time.time() - t) * 1e3, 1), "ms")
