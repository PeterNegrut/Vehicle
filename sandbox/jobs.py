"""Runs searches in separate processes, shares identical work, remembers results and can cancel."""
import json
import multiprocessing as mp
import os
import threading
from collections import OrderedDict
from concurrent.futures import CancelledError, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from itertools import count

from .simulate import Cancelled, Setup, simulate

SLOTS = 64  # searches that can be waiting or running at once
_shared = {}


def _start(progress, cancel):
    _shared.update(progress=progress, cancel=cancel)

    def follow_parent():  # never outlive the server, even if it is killed
        mp.parent_process().join()
        os._exit(0)

    threading.Thread(target=follow_parent, daemon=True).start()


def _work(slot: int, setup: Setup, planner: str) -> bytes:
    def on_step(readings):
        _shared["progress"][slot] = readings
        if _shared["cancel"][slot]:
            raise Cancelled

    return json.dumps(simulate(setup, planner, on_step), separators=(",", ":"), allow_nan=False).encode()


class Run:
    """One search. Races that need the same search share it."""

    def __init__(self, key, slot):
        self.key, self.slot, self.users, self.state, self.data, self.future = key, slot, 0, "running", None, None
        self.finished = 0  # readings, kept after the slot is handed on


class Jobs:
    def __init__(self, workers: int = 2, cache_bytes: int = 150_000_000, work=_work):
        self.workers, self.cache_bytes, self.work = workers, cache_bytes, work
        self.context = mp.get_context("spawn")
        self.progress, self.cancel = (self.context.Array("i", SLOTS, lock=False) for _ in range(2))
        self.lock = threading.RLock()
        self.free, self.ids = list(range(SLOTS)), count(1)
        self.active, self.cache, self.races = {}, OrderedDict(), OrderedDict()
        self.computed = 0  # searches actually run, for tests and for the status line
        self._new_pool()

    def _new_pool(self):
        self.pool = ProcessPoolExecutor(self.workers, mp_context=self.context, initializer=_start, initargs=(self.progress, self.cancel))

    def _run(self, key) -> Run:
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if key not in self.active:
            if not self.free:
                raise RuntimeError("Too many searches are waiting. Cancel one first.")
            run = Run(key, self.free.pop(0))
            self.progress[run.slot] = self.cancel[run.slot] = 0
            try:
                run.future = self.pool.submit(self.work, run.slot, *key)
            except BrokenProcessPool:
                self._new_pool()
                run.future = self.pool.submit(self.work, run.slot, *key)
            self.computed += 1
            self.active[key] = run
            run.future.add_done_callback(lambda f: self._done(run, f))
        return self.active[key]

    def _done(self, run, future):
        with self.lock:
            try:
                run.data, run.state = future.result(), "done"
            except (CancelledError, Cancelled):
                run.state = "cancelled"
            except BaseException as e:  # a crashed worker must not leave the browser waiting
                run.state = "cancelled" if self.cancel[run.slot] else "failed"
                print(f"search failed: {e!r}", flush=True)
            run.finished = self.progress[run.slot]
            self.free.append(run.slot)
            if self.active.get(run.key) is run:
                del self.active[run.key]
            if run.state == "done":
                self.cache[run.key] = run
                while sum(len(r.data) for r in self.cache.values()) > self.cache_bytes and len(self.cache) > 1:
                    self.cache.popitem(last=False)

    def race(self, setup: Setup, planners: list) -> str:
        with self.lock:
            runs = [self._run((setup, p)) for p in planners]
            for r in set(runs):
                r.users += 1
            name = str(next(self.ids))
            self.races[name] = runs
            while len(self.races) > 20:
                self.stop(next(iter(self.races)))
            return name

    def status(self, name: str) -> dict:
        with self.lock:
            runs = self.races[name]
            states = [r.state for r in runs]
            state = next((s for s in ("failed", "cancelled", "running") if s in states), "done")
            return dict(state=state, readings=[self.progress[r.slot] if r.state == "running" else r.finished for r in runs])

    def result(self, name: str) -> bytes | None:
        with self.lock:
            runs = self.races[name]
            return b'{"runs":[' + b",".join(r.data for r in runs) + b"]}" if all(r.state == "done" for r in runs) else None

    def stop(self, name: str) -> None:
        """Drop a race. Its searches stop too, unless another race still wants them."""
        with self.lock:
            for r in set(self.races.pop(name)):
                r.users -= 1
                if r.state == "running" and not r.users:
                    self.cancel[r.slot] = 1
                    self.active.pop(r.key, None)  # an identical request from now on starts fresh
                    r.future.cancel()

    def close(self):
        for slot in range(SLOTS):
            self.cancel[slot] = 1
        self.pool.shutdown(wait=True, cancel_futures=True)
