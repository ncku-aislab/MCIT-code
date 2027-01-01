# prof.py －－ 輕量級 thread-safe profiler
import time, threading, atexit, csv
from contextlib import contextmanager
from collections import defaultdict

_lock   = threading.Lock()
_stats  = defaultdict(lambda: {"n":0, "tot":0.0, "min":1e9, "max":0.0})

@contextmanager
def profile(tag:str):
    """with profile('inference'): ..."""
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    with _lock:
        s = _stats[tag]
        s["n"]   += 1
        s["tot"] += dt
        s["min"]  = dt if dt < s["min"] else s["min"]
        s["max"]  = dt if dt > s["max"] else s["max"]

def _dump():
    fname = f"profile_{int(time.time())}.csv"
    with open(fname, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["section","count","avg_ms","min_ms","max_ms"])
        for k,v in _stats.items():
            writer.writerow([k, v["n"],
                             round(v["tot"]/v["n"]*1e3,3),
                             round(v["min"]*1e3,3),
                             round(v["max"]*1e3,3)])
    print(f"[Profiler] report saved → {fname}")

atexit.register(_dump)