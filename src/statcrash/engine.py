"""Running the function many times, and deciding from the counts with guaranteed error rates."""
from __future__ import annotations

import contextlib
import ctypes
import functools
import math
import multiprocessing as mp
import os
import signal
import threading
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

ALPHAS = (0.05, 0.01)
#: Highest acceptable false-alarm rate at each alpha. 1.5 x alpha at 5% is Bradley's (1978) liberal
#: criterion; 1% gets 2 x alpha because small rates are harder for approximations to match.
LIMITS = (0.075, 0.02)


# --------------------------------------------------------------------------- evidence
def _log_evidence(k, n, p0, alts):
    """log of a mixture likelihood ratio against rate p0 (an e-process when every alt is on one side)."""
    a = np.asarray(alts)
    ll = k * np.log(a / p0) + (n - k) * np.log((1 - a) / (1 - p0))
    m = ll.max()
    return float(m + np.log(np.mean(np.exp(ll - m))))


def evidence_above(k, n, p0):
    """Evidence (log e-value) that the true rate exceeds p0. Valid however often it is looked at."""
    alts = [p0 + (1 - p0) * f for f in (0.01, 0.03, 0.08, 0.2, 0.45, 0.8)] + [p0 * 1.25]
    return _log_evidence(k, n, p0, alts)


def evidence_below(k, n, p0):
    """Evidence (log e-value) that the true rate is below p0."""
    return _log_evidence(k, n, p0, [p0 * f for f in (0.9, 0.8, 0.67, 0.4, 0.1)])


def clopper_pearson(k, n, level=0.95):
    """Exact confidence interval for a proportion, by bisection (keeps numpy the only dependency)."""
    if n == 0:
        return 0.0, 1.0
    tail = (1 - level) / 2
    logs = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])
    j = np.arange(n + 1)
    comb = logs[n] - logs[j] - logs[n - j]

    def upper_tail(p, lo):              # P(X >= lo)
        with np.errstate(divide="ignore"):
            t = comb[lo:] + j[lo:] * math.log(p) + (n - j[lo:]) * math.log1p(-p)
        return float(np.exp(t).sum())

    def solve(f):
        a, b = 1e-12, 1 - 1e-12
        for _ in range(60):
            m = (a + b) / 2
            a, b = (m, b) if f(m) else (a, m)
        return (a + b) / 2
    lo = 0.0 if k == 0 else solve(lambda p: upper_tail(p, k) < tail)
    hi = 1.0 if k == n else solve(lambda p: 1 - upper_tail(p, k + 1) > tail)
    return lo, hi


@dataclass
class Tally:
    """Counts for one scenario."""

    n: int = 0
    hits: list = field(default_factory=lambda: [0] * len(ALPHAS))
    failed: int = 0
    error: str = ""
    limits: tuple = LIMITS  # highest acceptable rate for each of the hits

    def add(self, other):
        self.n += other.n
        self.hits = [a + b for a, b in zip(self.hits, other.hits)]
        self.failed += other.failed
        self.error = self.error or other.error
        return self

    def rate(self, i=0):
        return self.hits[i] / self.n if self.n else 0.0

    def fail_evidence(self):
        """Evidence that at least one false-alarm rate is above its limit (average of e-values)."""
        ev = [evidence_above(k, self.n, lim) for k, lim in zip(self.hits, self.limits)] if self.n else [0.0]
        m = max(ev)
        return m + math.log(sum(math.exp(e - m) for e in ev) / len(ev))

    def ok_evidence(self):
        """Evidence that every false-alarm rate is below its limit (weakest link)."""
        if not self.n:
            return 0.0
        return min(evidence_below(k, self.n, lim) for k, lim in zip(self.hits, self.limits))

    def score(self):
        """How bad this looks so far, pulled toward the limit while there is little data."""
        return max((k + 2 * lim) / (self.n + 2) / lim for k, lim in zip(self.hits, self.limits))


# --------------------------------------------------------------------------- running
class CallTimeout(Exception):
    pass


@functools.lru_cache(maxsize=None)
def _stopped(seconds):
    """Another thread can only raise a class here, not an object with a message, so every limit gets a class."""
    return type("Stopped", (CallTimeout,), {"__str__": lambda self: f"no answer after {seconds} s"})


class _Job:
    def __init__(self, seconds):
        self.thread, self.end, self.error = ctypes.c_ulong(threading.get_ident()), time.monotonic() + seconds, _stopped(seconds)
        self.over = self.sending = self.sent = False


class _Watch:
    """One thread that looks every 0.05 s whether a call is late, and raises CallTimeout in the thread that waits for it."""

    def __init__(self):
        self.jobs = set()

    def look(self):
        while True:
            time.sleep(0.05 if self.jobs else 0.2)
            for job in tuple(self.jobs):
                if time.monotonic() > job.end:
                    self.jobs.discard(job)
                    job.sending = True  # before looking at "over": see _watched
                    if not job.over:
                        _raise_in(job.thread, ctypes.py_object(job.error))
                    job.sent = True


_raise_in = ctypes.pythonapi.PyThreadState_SetAsyncExc
_WATCHES = {}  # one for each process, because threads do not survive a fork


def _watch():
    pid = os.getpid()
    if pid not in _WATCHES:
        new = _Watch()
        if _WATCHES.setdefault(pid, new) is new:  # only one thread wins
            threading.Thread(target=new.look, daemon=True, name="statcrash time limit").start()
    return _WATCHES[pid]


@contextlib.contextmanager
def _watched(seconds):
    """A time limit without signals, for Windows and for threads.

    What runs inside must be a call. Python 3.12 and 3.13 can let the error of a loop pass by the handlers of the function that
    holds the loop, but not by those of its callers.

    There are no locks here, nor Python's own helpers that use them, such as Event: a lock can stay locked when the error arrives
    while it is taken. Instead each side first says what it does and then looks at the other. Either the watch sees that the call
    is over, or this thread sees that the error is on its way and takes it back.
    """
    jobs, job, arrived = _watch().jobs, _Job(seconds), False
    jobs.add(job)
    try:
        yield
    except job.error:
        arrived = True
        raise
    finally:
        job.over = True
        jobs.discard(job)
        if job.sending and not arrived:
            while not job.sent:
                time.sleep(0)
            _raise_in(job.thread, None)


@contextlib.contextmanager
def _time_limit(seconds):
    if not seconds:
        yield
        return
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        with _watched(seconds):
            yield
        return

    def boom(*_):
        raise CallTimeout(f"no answer after {seconds} s")
    old = signal.signal(signal.SIGALRM, boom)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


@contextlib.contextmanager
def quiet():
    with warnings.catch_warnings(), np.errstate(all="ignore"), open(os.devnull, "w") as null, \
            contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
        warnings.simplefilter("ignore")
        yield


def safe_p(call, args):
    """Call the function on private copies. Returns (p, "") or (nan, reason)."""
    try:
        p = float(call(*[np.array(a, copy=True) for a in args]))
    except CallTimeout:
        raise
    except Exception as e:            # whatever the function raises is a result, not our error
        return math.nan, f"{type(e).__name__}: {str(e)[:90]}"
    if not math.isfinite(p):
        return math.nan, "returned NaN"
    if p < -1e-9 or p > 1 + 1e-9:
        return math.nan, f"returned p = {p:.4g}, outside 0 to 1"
    return p, ""


def run_batch(call, make, seed, m, limit=30.0):
    """m simulated data sets from ``make(rng)``; failures never count as false alarms."""
    rng = np.random.default_rng(seed)
    np.random.seed(int(rng.integers(2 ** 32 - 1)))
    t = Tally()
    with quiet():
        for _ in range(m):
            args = make(rng)
            try:
                with _time_limit(limit):
                    p, why = safe_p(call, args)
            except CallTimeout as e:
                p, why = math.nan, str(e)
            t.n += 1
            if why:
                t.failed += 1
                t.error = t.error or why
            else:
                for i, a in enumerate(ALPHAS):
                    t.hits[i] += p <= a + 1e-12
            if t.failed >= 3 and "no answer" in t.error:
                break
    return t


_JOB = None      # (call, design) inherited by forked workers, so that lambdas need no pickling


def _work(task):
    kind, scenario, seed, m = task
    call, design = _JOB
    make = design.generate if kind == "null" else design.effects[kind]
    return run_batch(call, lambda rng: make(rng, scenario), seed, m)


class Runner:
    """Evaluates scenarios, in parallel where the platform allows it. Results depend only on ``seed``."""

    def __init__(self, call, design, seed=0, workers=None):
        self.job = (call, design)
        self.seeds = np.random.SeedSequence(seed)
        self.used = 0
        workers = min(os.cpu_count() or 1, 8) if workers is None else workers
        self.pool = None
        if workers > 1 and "fork" in mp.get_all_start_methods() and not mp.current_process().daemon:
            global _JOB
            _JOB = self.job
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                self.pool = mp.get_context("fork").Pool(workers)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool:
            self.pool.terminate()
            self.pool.join()

    def many(self, scenarios, m, kind="null", chunk=125):
        """One Tally per scenario, m simulations each."""
        tasks, owner = [], []
        for i, sc in enumerate(scenarios):
            left = m
            while left > 0:
                b = min(chunk, left)
                tasks.append((kind, sc, self.seeds.spawn(1)[0], b))
                owner.append(i)
                left -= b
        global _JOB
        _JOB = self.job
        got = self.pool.map(_work, tasks, chunksize=1) if self.pool else list(map(_work, tasks))
        out = [Tally() for _ in scenarios]
        for i, t in zip(owner, got):
            out[i].add(t)
            self.used += t.n
        return out

    def decide(self, scenario, cap, need=math.log(100), start=250, give_up=math.log(100)):
        """Keep simulating until the scenario is clearly bad (True), clearly fine (False), or cap (None)."""
        t, m = Tally(), start
        while True:
            t.add(self.many([scenario], m)[0])
            if t.fail_evidence() >= need:
                return True, t
            if t.ok_evidence() >= give_up:
                return False, t
            if t.n >= cap:
                return None, t
            m = min(t.n, cap - t.n)

    def wasteful(self, scenario, floor=ALPHAS[0] / 2, need=math.log(1e4), cap=8000):
        """The tally if the 5% false-alarm rate is certainly below ``floor``, otherwise None."""
        t, m = Tally(), 500
        while t.n < cap:
            t.add(self.many([scenario], m)[0])
            if t.failed > 0.5 * t.n or t.rate() > floor * 1.3:
                return None
            if evidence_below(t.hits[0], t.n, floor) >= need:
                return t
            m = min(t.n, cap - t.n)
        return None
