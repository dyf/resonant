"""The Python suites in parts, and what their tests take (docs/development.md). A suite's times.json holds what each test
took on GitHub's machines, those over a few seconds: test/browser in seconds, test/native in core-seconds (its conftest.py).

    --part 2/5        runs one of 5 parts that take about as long; together they are every test, each once
    --times FILE      writes what this run took, in the same form (test/times.py puts the parts' together)

On GitHub the end of a run names the tests that took much longer than recorded."""
import json
import os
from pathlib import Path

import pytest

FEW = 3   # a test that takes less isn't in the file, and counts as half a second
TOOK = {}   # a suite's folder: { a test: what it took }


def pytest_addoption(parser):
    parser.addoption('--part', metavar='I/N', help='only part I of N, balanced by the suite\'s times.json')
    parser.addoption('--times', metavar='FILE', help='write what each test took')


def recorded(suite):
    f = suite / 'times.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else {}


def name_of(item):
    return item.nodeid.rpartition('/')[2] if '[' not in item.nodeid else item.nodeid.partition('[')[0].rpartition('/')[2] + '[' + item.nodeid.partition('[')[2]


def parts(took, n):
    """the tests of { test: what it takes } in n lists, the longest first, each to the list with the least so far"""
    lists, sums = [[] for _ in range(n)], [0] * n
    for k in sorted(took, key=lambda k: (-took[k], k)):
        i = sums.index(min(sums))
        lists[i].append(k)
        sums[i] += took[k]
    return lists


def pytest_collection_modifyitems(config, items):
    if not config.getoption('--part'):
        return
    i, n = map(int, config.getoption('--part').split('/'))
    if not 1 <= i <= n:
        raise pytest.UsageError(f'--part {i}/{n}: the first is 1/{n}')
    was = {x.path.parent: recorded(x.path.parent) for x in items}
    test, took = lambda x: x.nodeid.partition('[')[0], {}   # (its variants stay together: they listen to the same sounds)
    for x in items:
        took[test(x)] = took.get(test(x), 0) + was[x.path.parent].get(name_of(x), 0.5)
    mine = set(parts(took, n)[i - 1])
    config.hook.pytest_deselected(items=[x for x in items if test(x) not in mine])
    items[:] = [x for x in items if test(x) in mine]


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    report = yield   # (test/native's has said what it took in cores)
    took = TOOK.setdefault(item.path.parent, {})
    took[name_of(item)] = took.get(name_of(item), 0) + report.duration * getattr(item, 'cores', 1)
    return report


def pytest_terminal_summary(terminalreporter, config):
    if config.getoption('--times'):
        Path(config.getoption('--times')).write_text(json.dumps({s.name: t for s, t in TOOK.items()}, indent=0), encoding='utf-8')
    if not os.environ.get('GITHUB_ACTIONS'):   # the times are its machines'
        return
    for suite, took in TOOK.items():
        was = recorded(suite)
        slow = [f'{k}: {took[k]:.0f} s, {was.get(k, FEW)} recorded' for k in sorted(took) if took[k] > 2 * was.get(k, FEW) + 20]
        total, before = (sum(d[k] for k in took if k in was) for d in (took, was))
        if before and total > 1.5 * before:
            slow.append(f'these tests together: {total:.0f} s, {before} recorded')
        for line in slow:
            terminalreporter.write_line(f'::warning title=Slower than it was::{line}')
        if os.environ.get('GITHUB_STEP_SUMMARY'):
            with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as f:
                f.write(f'test/{suite.name}: {total:.0f} s, {before} recorded ({suite.name}/times.json)\n\n' + ''.join(f'- Slower: {x}\n' for x in slow))
