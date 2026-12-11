"""Summarize an Nsight Systems SQLite export with SLRD model_prediction ranges.

Use one warm process. GPU time is a sum of correlated kernel durations,
not wall time. Scope and synchronization counts refer to the launch thread.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3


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
    kernels = defaultdict(lambda: [0, 0])
    for tid, timeline in events.items():
        timeline.sort(key=lambda t: (t[0], -t[1]))
        roots = [(a, b) for a, b, label in timeline if label.endswith("/model_prediction")]
        if not roots:
            continue
        pending = iter(timeline)
        nxt = next(pending, None)
        stack = []
        # Nsight encodes the process in the upper bits of globalTid.
        pid = tid & ~0xffffff
        query = """SELECT start,correlationId,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME
                   WHERE globalTid=? AND start>=? AND start<? ORDER BY start"""
        for ts, cid, api in db.execute(query, (tid, roots[0][0], max(b for _, b in roots))):
            while nxt and nxt[0] <= ts:
                a, b, name = nxt
                while stack and stack[-1][0] <= a:
                    stack.pop()
                if name.endswith("/model_prediction"):
                    if stack:
                        raise ValueError("nested model ranges are ambiguous")
                    stage = name.split("/")[1]
                elif not stack:
                    nxt = next(pending, None)
                    continue
                if stack and stack[-1][0] < b:
                    raise ValueError("overlapping NVTX ranges on one thread")
                scope = (stage, re.sub(r"/block_\d+$", "/block", name))
                ranges[scope][0] += 1
                ranges[scope][1] += b-a
                stack.append((b, scope))
                nxt = next(pending, None)
            while stack and stack[-1][0] <= ts:
                stack.pop()
            if not stack:
                continue
            scope = stack[-1][1]
            api = strings[api]
            if "Synchronize" in api:
                ranges[scope][2] += 1
            if "Memcpy" in api:
                ranges[scope][3] += 1
            if "Launch" in api:
                if (pid, cid) in launches:
                    raise ValueError("duplicate launch correlation ID")
                launches[pid, cid] = scope
    if not launches:
        raise ValueError("no correlated runtime launches within SLRD model predictions")
    query = """SELECT globalPid,correlationId,deviceId,shortName,demangledName,
                      gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,end-start
               FROM CUPTI_ACTIVITY_KIND_KERNEL"""
    for pid, cid, gpu, name, signature, *geometry, ns in db.execute(query):
        scope = launches.get((pid, cid))
        if scope is None:
            continue
        key = (*scope, gpu, name, signature, *geometry)
        kernels[key][0] += 1
        kernels[key][1] += ns
    if not kernels:
        raise ValueError("no kernels matched the runtime launch process and correlation IDs")
    return {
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
