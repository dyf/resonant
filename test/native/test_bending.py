"""The corrected bending's weights in the engine are what test/reference/bending_weights.py works out."""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'test' / 'reference'))
import bending_weights  # noqa: E402


def test_the_weights_are_the_ones_worked_out():
    source = (ROOT / 'runtime' / 'src' / 'plate_steps.hpp').read_text(encoding='utf-8')
    body = re.search(r'WEIGHTS\[2\]\[33\] = \{\n(.*?)\n\};', source, re.S)[1]
    mine = np.array([float(x) for x in re.findall(r'-?\d+\.\d+(?=f)', body)]).reshape(2, 33)
    assert np.abs(mine - bending_weights.table()).max() < 6e-5
    assert float(re.search(r'WEIGHT_STEP = ([\d.]+)f', source)[1]) == bending_weights.STEP
