"""The public-domain songs (examples/songs): each reads, says what it was written from, plays the notes that were compared with
its source, and sounds; and the page's Song menu has them all.

    npm run runtime && uv run pytest test/native/test_public_domain.py
"""
import re
import zlib

import pytest

import renders as R
from test_songs import PY, sounds

pytestmark = [pytest.mark.side_by_side, pytest.mark.skipif(not (PY / 'resonant' / 'songs.py').exists(),
                                                           reason='needs the Python module: uv sync && npm run runtime')]
SONGS = sorted((R.ROOT / 'examples' / 'songs').glob('*.txt'))

# the notes the piano and the guitar play, as they were when they were compared with the sources: how many, and the CRC-32
# of their times (ms) and pitches. A change here means a song no longer plays what its source says, or is played at another speed
CHECKED = {
    'bach-prelude': (549, 275775240),
    'frankie-and-johnny': (82, 1665191733),
    'irish-washerwoman': (380, 2088608293),
    'joplin-maple-leaf': (1416, 1020293894),
    'morton-jelly-roll': (516, 3582430367),
    'satie-gymnopedie': (228, 3362435546),
    'soldiers-joy': (456, 1631513381),
    'sousa-stars-and-stripes': (1437, 388430939),
    'swing-low': (290, 2036936583),
    'villoldo-el-choclo': (676, 509737855),
}


@pytest.mark.parametrize('path', SONGS, ids=lambda p: p.stem)
def test_a_song(path):
    import resonant
    text = path.read_text(encoding='utf-8')
    top = [line[2:] for line in text.splitlines()[1:] if line.startswith('#')]
    assert re.search(r'\b1[789]\d\d', top[0] + top[1]), 'when it is from, and what it was written from'
    score = resonant.notation_score(text)
    notes = sorted((round(e['t'] * 1000), e['pitch']) for e in score['events']
                   if e['piece'] in ('piano', 'guitar') and e.get('gesture') == 'note' and e.get('on', True))
    assert (len(notes), zlib.crc32(repr(notes).encode())) == CHECKED[path.stem]
    assert resonant.compare_scores(text, resonant.standard_notation(text)).distance == 0
    sounds(text, 5)


def test_all_ten():
    """they are all here, in the list beside them and in the page's menu"""
    names = {p.stem for p in SONGS}
    menu = (R.ROOT / 'src' / 'app' / 'songs.js').read_text(encoding='utf-8')
    listed = (R.ROOT / 'examples' / 'songs' / 'README.md').read_text(encoding='utf-8')
    assert names == set(CHECKED) and len(names) == 10
    assert set(re.findall(r'examples/songs/([\w-]+)\.txt', menu)) == names == set(re.findall(r'^\| `([\w-]+)\.txt`', listed, re.M))
