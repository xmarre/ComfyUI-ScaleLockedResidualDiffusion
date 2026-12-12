"""Summarize an Nsight Systems SQLite export with SLRD model_prediction ranges.

GPU sums count all correlated kernel durations; unions count overlapping work
once per device. Scope/API attribution is exclusive to the innermost range on
the runtime launch thread. Block attribution requires an enclosing block range.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3


_BLOCK = re.compile(r"/block_(\d+)$")
_NATIVE_FORWARD = "Krea2/native_forward"


class KernelTime:
    """Streaming interval union; callers supply nondecreasing start times."""

    def __init__(self):
        self.count = self.total = self.union = 0
        self.end = None

    def add(self, start, end):
        self.count += 1
        self.total += end - start
        self.union += max(0, end - max(start, self.end if self.end is not None else start))
        self.end = end if self.end is None else max(self.end, end)

    def report(self):
        return dict(launches=self.count, kernel_ms=self.total / 1e6,
                    gpu_busy_ms=self.union / 1e6)


def summarize(db):
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    events = defaultdict(list)
    for start, end, tid, name, key in db.execute(
            "SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS WHERE end > start"):
        name = name or strings.get(key, "")
        if name.startswith(("SLRD/", "CK/Sol/", "Krea2/")):
            events[tid].append((start, end, name))
    launches = {}
    ranges = defaultdict(lambda: [0, 0, 0, 0])
    roots_by_stage = defaultdict(list)
    native_per_prediction = defaultdict(list)
    kernels = defaultdict(lambda: [0, 0])
    stage_gpu = defaultdict(KernelTime)
    scope_gpu = defaultdict(KernelTime)
    block_gpu = defaultdict(KernelTime)
    block_scope_gpu = defaultdict(KernelTime)
    matched_launches = set()
    runtime_launch_counts = defaultdict(int)
    unattributed_kernels = 0
    for tid, timeline in events.items():
        timeline.sort(key=lambda t: (t[0], -t[1]))
        # Construct the range hierarchy independently of CUDA API calls, so
        # empty spans and trailing host-only spans are counted as well.
        valid = []
        stack = []
        roots = []
        for a, b, name in timeline:
            while stack and stack[-1][0] <= a:
                stack.pop()
            if name.startswith("SLRD/") and name.endswith("/model_prediction"):
                if stack:
                    raise ValueError("nested model ranges are ambiguous")
                stage = name.split("/")[1]
                roots.append((a, b))
                roots_by_stage[stage].append((a, b))
                native_per_prediction[stage].append(0)
            elif not stack:
                continue
            if stack and stack[-1][0] < b:
                raise ValueError("overlapping NVTX ranges on one thread")
            match = _BLOCK.search(name)
            block = int(match.group(1)) if match else (stack[-1][2] if stack else None)
            scope = (stage, _BLOCK.sub("/block", name))
            if name == _NATIVE_FORWARD:
                native_per_prediction[stage][-1] += 1
            ranges[scope][0] += 1
            ranges[scope][1] += b - a
            stack.append((b, scope, block))
            valid.append((a, b, scope, block))
        if not roots:
            continue
        pending = iter(valid)
        nxt = next(pending, None)
        stack = []
        # Nsight encodes the process in the upper bits of globalTid.
        pid = tid & ~0xffffff
        query = """SELECT start,correlationId,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME
                   WHERE globalTid=? AND start>=? AND start<? ORDER BY start"""
        for ts, cid, api in db.execute(query, (tid, roots[0][0], max(b for _, b in roots))):
            while nxt and nxt[0] <= ts:
                a, b, scope, block = nxt
                while stack and stack[-1][0] <= a:
                    stack.pop()
                stack.append((b, scope, block))
                nxt = next(pending, None)
            while stack and stack[-1][0] <= ts:
                stack.pop()
            if not stack:
                continue
            _, scope, block = stack[-1]
            api = strings[api]
            if "Synchronize" in api:
                ranges[scope][2] += 1
            if "Memcpy" in api:
                ranges[scope][3] += 1
            if "Launch" in api:
                if (pid, cid) in launches:
                    raise ValueError("duplicate launch correlation ID")
                launches[pid, cid] = (scope, block)
                runtime_launch_counts[scope[0]] += 1
    if not launches:
        raise ValueError("no correlated runtime launches within SLRD model predictions")
    query = """SELECT globalPid,correlationId,deviceId,shortName,demangledName,
                      gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,start,end
               FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start,end"""
    for pid, cid, gpu, name, signature, *geometry, start, end in db.execute(query):
        attribution = launches.get((pid, cid))
        if attribution is None:
            unattributed_kernels += 1
            continue
        if end < start:
            raise ValueError("invalid kernel interval")
        matched_launches.add((pid, cid))
        scope, block = attribution
        stage, label = scope
        key = (*scope, gpu, name, signature, *geometry)
        kernels[key][0] += 1
        kernels[key][1] += end - start
        stage_gpu[stage, gpu].add(start, end)
        scope_gpu[stage, label, gpu].add(start, end)
        block_gpu[stage, block, gpu].add(start, end)
        block_scope_gpu[stage, block, label, gpu].add(start, end)
    if not kernels:
        raise ValueError("no kernels matched the runtime launch process and correlation IDs")
    matched_counts = defaultdict(int)
    for key in matched_launches:
        matched_counts[launches[key][0][0]] += 1
    stage_rows = []
    for stage, roots in sorted(roots_by_stage.items()):
        host = KernelTime()
        for a, b in sorted(roots):
            host.add(a, b)
        stage_rows.append(dict(stage=stage, model_predictions=len(roots),
                               inclusive_host_ms=host.total / 1e6,
                               host_busy_ms=host.union / 1e6,
                               runtime_launch_apis=runtime_launch_counts[stage],
                               matched_runtime_launch_apis=matched_counts[stage]))
    return {
        "schema_version": 3,
        # No markers in older or partially instrumented captures. Keep the
        # observed histogram separate from the count of sampler requests.
        "native_forward_markers": [
            dict(stage=stage, markers=sum(counts),
                 predictions_by_marker_count=dict(sorted(Counter(counts).items())))
            for stage, counts in sorted(native_per_prediction.items()) if any(counts)
        ],
        "stages": stage_rows,
        "stage_gpu": [dict(stage=s, device=gpu, **timing.report())
                      for (s, gpu), timing in stage_gpu.items()],
        "scope_gpu": [dict(stage=s, scope=n, device=gpu, **timing.report())
                      for (s, n, gpu), timing in scope_gpu.items()],
        "block_gpu": [dict(stage=s, block=b, device=gpu, **timing.report())
                      for (s, b, gpu), timing in block_gpu.items()],
        "block_scope_gpu": [dict(stage=s, block=b, scope=n, device=gpu, **timing.report())
                            for (s, b, n, gpu), timing in block_scope_gpu.items()],
        "unattributed_kernels_in_export": unattributed_kernels,
        "ranges": [dict(stage=s, scope=n, calls=c, inclusive_host_ms=ns/1e6,
                        sync_apis=sync, memcpy_apis=copies)
                   for (s, n), (c, ns, sync, copies) in ranges.items()],
        "kernels": [dict(stage=s, scope=n, device=gpu, name=strings[name], signature_id=sig,
                         grid=geom[:3], block=geom[3:6], registers=geom[-1], launches=c, kernel_ms=ns/1e6)
                    for (s, n, gpu, name, sig, *geom), (c, ns) in
                    sorted(kernels.items(), key=lambda row: -row[1][1])],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(json.dumps(summarize(db), allow_nan=False))
