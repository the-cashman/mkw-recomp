// MKW_GAMELIB_B (gamelib.c): other builds of the game's generated C beside the library, compared with it inside one run.
// Apart from cpu/dispatch.h and gamelib.h: their text is in the game code's id (tools/build/build.py game_id).
#pragma once
#include "dispatch.h"

#define GAMELIB_MAX_B 7
#define MAX_MODULES_B 16

int rt_gamelib_others(void);                       // gamelib.c: how many other builds, loaded at the first call
int rt_linked_modules_b(int k, RtModule *out, int max);   // the modules of other build k (from 0)
// dispatch.c: build a table for each other build too (before rt_dispatch_init); rt_dispatch_side(k) sends the indirect
// calls to other build k (from 1) from then on, 0 back to the library's. Nothing without others.
void rt_dispatch_others(int n, const RtModule (*mods)[MAX_MODULES_B]);
void rt_dispatch_side(int k);
void rt_gamelib_frame(void);                       // gamelib.c, every present: the build of this MKW_AB block
void rt_gamelib_exit(void);                        // plat_exit: the counts of a library that writes a compiler profile
int rt_gamelib_side(void);                         // that build's number (0: the library), -1 without others
