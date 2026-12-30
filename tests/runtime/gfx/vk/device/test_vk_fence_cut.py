"""What the game's fence waits see (gdone in runtime/gfx/vk/device/vk_sync.c, MKW_FENCE_CUT), cut from the real source:

- game_reached moves gdone to a value whose game side effects ran, never back, and past the game's empty submissions
  right after it, which have no work of their own; not past one with work, nor past the newest submitted value.
- run_due runs a queue's side effects in order up to a value and leaves the later ones.

Usage: uv run pytest tests/runtime/gfx/vk/device/test_vk_fence_cut.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/device/vk_sync.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t fence; void (*fn)(void *); void *arg; } Pending;
typedef struct { Pending *q; int head, n, cap; } PendQ;
#define CUTS 8
static uint64_t done, gdone, issued, gempty[CUTS];
static int st_lock, cv_done;
static void (*comp_cb_fn)(void *);
static int64_t comp_cb_since;
static uint64_t kern_now_ns(void) { return 1; }
static int vk_tl_on(void) { return 0; }
static void cb_note(void (*fn)(void *), uint64_t ns) { (void)fn, (void)ns; }
static void plat_mutex_lock(int *m) { (void)m; }
static void plat_mutex_unlock(int *m) { (void)m; }
static void plat_cond_broadcast(int *c) { (void)c; printf("woken "); }
static void vk_tl_reached(uint64_t a, uint64_t b, int d) { (void)a, (void)b, (void)d; }

#include "due.inc"
#include "reached.inc"

static void say(void *arg) { printf("%s ", (const char *)arg); }

int main(int argc, char **argv) {
    if (!strcmp(argv[1], "reached")) {   // gdone issued value empty...
        gdone = strtoull(argv[2], 0, 0), issued = strtoull(argv[3], 0, 0);
        for (int i = 5; i < argc; i++) { uint64_t f = strtoull(argv[i], 0, 0); gempty[f % CUTS] = f; }
        game_reached(strtoull(argv[4], 0, 0));
        printf("%llu\n", (unsigned long long)gdone);
    } else {
        Pending p[] = {{5, say, "a"}, {5, say, "b"}, {6, say, "c"}, {7, say, "d"}};
        PendQ q = {p, 0, 4, 4};
        run_due(&q, 6);
        printf("left %d\n", q.n);
        (void)done;
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {
        "due.inc": srccut.function(SOURCE, "static int due(") + "\n" + srccut.function(SOURCE, "static void run_due("),
        "reached.inc": srccut.function(SOURCE, "static uint64_t with_empty(uint64_t v) {")
        + "\n"
        + srccut.function(SOURCE, "static void game_reached("),
    }
    return srccut.build(tmp_path_factory.mktemp("fence_cut"), HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror"))


@pytest.mark.parametrize(
    ("args", "line"),
    [
        (("10", "12", "11"), "woken 11"),
        (("10", "12", "11", "12"), "woken 12"),  # 12 has nothing in it: done with 11
        (("10", "13", "11", "12", "13"), "woken 13"),
        (("10", "13", "11", "13"), "woken 11"),  # 12 has work
        (("10", "11", "11", "12"), "woken 11"),  # 12 is not submitted yet
        (("11", "12", "11", "12"), "woken 12"),  # submitted now: the game was told 11 is done
        (("12", "12", "11"), "12"),  # never back
    ],
)
def test_reached(exe: Path, args: tuple[str, ...], line: str) -> None:
    assert srccut.run(exe, "reached", *args).stdout.splitlines() == [line]


def test_due_in_order(exe: Path) -> None:
    assert srccut.run(exe, "due").stdout.splitlines() == ["a b c left 1"]
