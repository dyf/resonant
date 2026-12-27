"""Starts the tests marked side_by_side all at once (together.py), each on a thread of its own, its result given when
pytest comes to it. The others go first, one after another with the machine to themselves: those that time something
(@pytest.mark.alone), and those that take a fixture (but tmp_path), which belong to one test at a time.
What a test took is said in core-seconds: seconds times the cores it held (all of them, by itself)."""
import shutil
import sys
import tempfile
import threading
from concurrent.futures import Future
from pathlib import Path

import pytest

from together import CORES, USED

PY = Path(__file__).resolve().parents[2] / 'build-native' / 'python'
if str(PY) not in sys.path:   # (the module as built here: npm run runtime)
    sys.path.insert(0, str(PY))

STARTED = {}   # a test's id: its result to be, and the core-seconds of the sounds it made


def pytest_configure(config):
    config.addinivalue_line('markers', 'side_by_side: start this file\'s tests with the others\' (test/native/together.py)')
    config.addinivalue_line('markers', 'alone: not this one: it needs the machine to itself')


def params(item):
    return item.callspec.params if hasattr(item, 'callspec') else {}


def beside(item):
    return (item.get_closest_marker('side_by_side') and not item.get_closest_marker('alone')
            and not any(m.name in ('skip', 'skipif') for m in item.own_markers)
            and not set(item.fixturenames) - set(params(item)) - {'tmp_path', 'tmp_path_factory', 'request'})


@pytest.hookimpl(trylast=True)   # (after test/conftest.py has taken a part)
def pytest_collection_modifyitems(items):
    items.sort(key=lambda item: bool(beside(item)))   # (the rest in their order)


def start(item):
    result = STARTED[item.nodeid] = Future()

    def run():
        given, d, error, used = dict(params(item)), None, None, []
        USED.set(used)
        try:
            if 'tmp_path' in item.fixturenames:
                d = given['tmp_path'] = Path(tempfile.mkdtemp(prefix='resonant-'))
            item.obj(**given)
        except BaseException as e:   # (a skip is one)
            error = e
        finally:
            if d:
                shutil.rmtree(d, ignore_errors=True)
        result.used = sum(used)
        result.set_result(error)
    threading.Thread(target=run, daemon=True).start()


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if not beside(pyfuncitem):
        return None
    if pyfuncitem.nodeid not in STARTED:
        for item in pyfuncitem.session.items:
            if beside(item):
                start(item)
    error = STARTED[pyfuncitem.nodeid].result()
    if error is not None:
        raise error
    return True


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if call.when == 'call' and item.nodeid in STARTED:
        report.duration = STARTED[item.nodeid].used   # not how long pytest waited for it
    item.cores = 1 if item.nodeid in STARTED else CORES
    return report
