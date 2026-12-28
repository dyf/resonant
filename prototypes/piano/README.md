# Piano prototype (issue 77)

Work in progress, not part of the engine. One note, middle C: a felt hammer, three stiff strings, a bridge on a ribbed spruce
plate, the strings no hammer strikes, and the strings' lengthwise pull. `middle_c.json` was approved by ear.

    clang -O3 -march=native -ffast-math -shared -o note.dll note.c
    uv run python piano.py

Fitted to the Salamander Grand Piano (Yamaha C5) by Alexander Holm, CC BY 3.0. The recordings are not in the repository.
