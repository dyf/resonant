"""Tests side by side (docs/development.md): a voice hardly gains from a second core, and a suite has hundreds of sounds
to make, so most are made on one thread and as many at a time as there are cores. (Any number of threads gives the
same bits: test_threads.py.) A file asks for it with

    pytestmark = pytest.mark.side_by_side

and makes its sounds by `rendered`, or in `cores(n)` where something else makes them, so that no more is asked of the
machine at once than it has; conftest.py then starts all such tests at the same time. `once` keeps a sound several
tests listen to. A test that times something says @pytest.mark.alone. RESONANT_TEST_CORES=8 leaves the rest of the
machine to others.
"""
import contextlib
import contextvars
import functools
import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

CORES = int(os.environ.get('RESONANT_TEST_CORES') or os.cpu_count() or 1)
free, ones, change = CORES, 0, threading.Condition()   # ones: how many wait for a single core
USED = contextvars.ContextVar('used')   # a test's list of the core-seconds it had (conftest.py)


@contextlib.contextmanager
def cores(n=1):
    """n cores (0: all of them) for as long as it lasts. Who wants one goes first: to gather several, cores must idle until
    the longest sound being made is done"""
    global free, ones
    n = min(n or CORES, CORES)
    with change:
        ones += n == 1
        change.wait_for(lambda: free >= n and (n == 1 or not ones))
        ones -= n == 1
        free -= n
        change.notify_all()
    t = time.perf_counter()
    try:
        yield
    finally:
        USED.get([]).append(n * (time.perf_counter() - t))
        with change:
            free += n
            change.notify_all()


def session(**settings):
    import resonant
    return resonant.Session(threads=1, **settings)


def rendered(s, seconds=None, **more):
    """s.render(seconds, ...), when the cores it uses are free"""
    with cores(s.threads):
        return s.render(seconds=seconds, **more)


def together(f, jobs):
    """[f(job) for job in jobs], at the same time (the sounds in f wait for a core each)"""
    jobs = list(jobs)
    with ThreadPoolExecutor(max(1, len(jobs))) as ex:
        return [r.result() for r in [ex.submit(contextvars.copy_context().run, f, job) for job in jobs]]


def once(f):
    """f, each different call made once, also when several tests ask for it at the same time"""
    made, lock = {}, threading.Lock()

    @functools.wraps(f)
    def call(*args, **kw):
        key = json.dumps([args, kw], sort_keys=True)
        with lock:
            mine = key not in made
            got = made.setdefault(key, Future())
        if mine:
            try:
                got.set_result(f(*args, **kw))
            except BaseException as e:
                got.set_exception(e)
        return got.result()
    return call
