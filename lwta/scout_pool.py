"""Worker pool for the scout scripts that uses spare threads and backs off when the machine is busy.

Workers run at below-normal priority, so anything else (a game) gets the CPU first. Every 2 s the
pool also reads how busy the whole machine is, subtracts its own running tasks, and lets only as
many tasks run as keep the whole machine under CEILING. It steps down at once and back up by two
at a time. One task is one episode (a second or two), so a step down takes effect within seconds.

    from lwta.scout_pool import imap
    for result in imap(work, tasks):        # like Pool.imap_unordered
        ...

SCOUT_WORKERS sets the most it will ever use (default 16).

Nov 27: the first version kept all but 4 threads busy whatever else was running, and took the
machine to 90-99% while An was using it. Priority alone does not protect other programs: they
still share cores and cache with the workers.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from multiprocessing import Pool

CEILING = 0.6                            # share of the machine's threads it lets everything together use
MOST = int(os.environ.get("SCOUT_WORKERS", "16"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # workers inherit it: one thread each, no idle spinning


def _low_priority():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)     # BELOW_NORMAL_PRIORITY_CLASS
    else:
        os.nice(10)


def _cpu_times():
    """(idle, total) since boot, in the machine's own units."""
    if os.name == "nt":
        idle, kernel, user = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return idle.value, kernel.value + user.value          # kernel time includes idle time
    with open("/proc/stat") as f:
        t = [float(v) for v in f.readline().split()[1:]]
    return t[3] + t[4], sum(t)


class LoadPool:
    """The same pool kept across many ``imap`` calls (a training loop), so it is not restarted and
    does not ramp up from two tasks again every round."""

    def __init__(self, most: int = MOST, least: int = 2):
        self.threads = os.cpu_count() or 8
        self.most, self.least = max(least, min(most, int(CEILING * self.threads))), least
        self.allowed, self.last, self.then = least, 0.0, _cpu_times()
        self.pool = Pool(self.most, initializer=_low_priority)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.terminate()

    def imap(self, fn, tasks):
        todo, running = list(tasks)[::-1], []
        while todo or running:
            if time.time() - self.last >= 2.0:
                now = _cpu_times()
                busy = 1.0 - (now[0] - self.then[0]) / max(now[1] - self.then[1], 1)
                others = max(busy * self.threads - len(running), 0.0)       # threads used by everything else
                want = int(max(self.least, min(self.most, CEILING * self.threads - others, self.allowed + 2)))
                if want != self.allowed and self.last:
                    print(f"[pool] other programs use about {others:.0f} threads: running {want} tasks at once",
                          file=sys.stderr, flush=True)
                self.allowed, self.last, self.then = want, time.time(), now
            while todo and len(running) < self.allowed:
                running.append(self.pool.apply_async(fn, (todo.pop(),)))
            done = [r for r in running if r.ready()]
            for r in done:
                running.remove(r)
                yield r.get()
            if not done:
                time.sleep(0.05)


def imap(fn, tasks, most: int = MOST, least: int = 2):
    with LoadPool(most, least) as pool:
        yield from pool.imap(fn, tasks)
