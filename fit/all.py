"""Every fit, by name."""
from .cymbals import CYMBALS
from .drums import DRUMS
from .strings import STRINGS

FITS = {**DRUMS, **STRINGS, **CYMBALS}
