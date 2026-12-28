"""Every fit, by name."""
from .cymbals import CYMBALS
from .drums import DRUMS
from .piano import PIANO
from .strings import STRINGS

FITS = {**DRUMS, **STRINGS, **CYMBALS, **PIANO}
