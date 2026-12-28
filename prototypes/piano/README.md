# Piano prototype (issue 77)

Work in progress, not part of the engine. Any of the 88 keys: a felt hammer, one to three stiff strings, a bridge on a ribbed
spruce plate all keys share, the strings no hammer strikes, and the strings' lengthwise pull. `middle_c.json`: middle C
alone, approved by ear. `keys.json`: what the recordings measure of each note (`keys.py`). `fit_keyboard.py`: one piano
for all of them. `grand.c`, `grand.py`: the whole piano, every string on the bridges, dampers, note releases and the pedal, at
48 kHz. `haze.py`: what lies between the tones. `letgo.py`: note releases against the recorded ones.

    clang -O3 -march=native -ffast-math -shared -o note.dll note.c
    clang -O3 -march=native -mprefer-vector-width=512 -ffast-math -shared -o grand.dll grand.c
    uv run python piano.py

Fitted to the Salamander Grand Piano (Yamaha C5) by Alexander Holm, CC BY 3.0. The recordings are not in the repository.
