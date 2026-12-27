"""Puts what GitHub's jobs say their tests took (conftest.py --times) into each suite's times.json, by which the parts are
balanced and a slower test is noticed:

    gh run download <run> --repo dyf/resonant --pattern "times-*" --dir times
    uv run python test/times.py times
"""
import json
import sys
from pathlib import Path

from conftest import FEW

suites = {}
for f in sorted(Path(sys.argv[1]).rglob('*.json')):
    for suite, took in json.loads(f.read_text(encoding='utf-8')).items():
        suites.setdefault(suite, {}).update(took)
for suite, took in suites.items():
    out = Path(__file__).parent / suite / 'times.json'
    out.write_text(json.dumps({k: round(v) for k, v in sorted(took.items()) if v >= FEW}, indent=1) + '\n', encoding='utf-8')
    print(f'{out}: {len(took)} tests, {sum(took.values()):.0f} s')
