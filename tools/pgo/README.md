# tools/pgo

Trained profiles: how often each function and branch ran in training races (clang's indexed format, LLVM 22, packed with
zstd). They hold the addresses of functions and counts, no game code.

| File | What it is |
|---|---|
| `mkw-100.profdata.zst` | MKW 1.0.0 (`main`, `subsdk0`, `sdk`) and the runtime: a two-player and a one-player race of 40 s, 27/12/2026 |
| `mkw-180.profdata.zst` | MKW 1.8.0 and the runtime: the same two races, 28/12/2026 |
| `mkw-190.profdata.zst` | MKW 1.9.0 and the runtime: the same two races, 28/12/2026 |
| `radv.profdata.zst` | Mesa's RADV (LLVM 23's IR profile), for `tools/build/radv.py`: a Grand Prix race of 60 s on Moo Moo Meadows at 4K with FSR 4, RX 7900 XT, Mesa 26.3.3, 30/12/2026 |

`tools/prepare/gamecode.py` compiles the game code of that version with it (`MKW_PGO`: `0` leaves it out, `1` takes it on
AArch64 too, where it has not been measured), and `build.py --pgo` the release's Linux and Windows runtimes. How to train
one again: `tools/build/pgo.py`. A function whose generated C or runtime source changed since only loses its counts.
