"""Which pools a part's shadow sync takes when the last large submission's are synced ahead of their first use
(runtime/gfx/vk/mem/vk_mem_shadow.c, MKW_SHADOW_AHEAD), cut from the real source with the recording, the early thread and
the sync played by a script: a pool the recording resolved is synced before the part is sent, whatever the early thread
got to; one only expected is left to it; the submission's last sync leaves none for the next.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_mem_shadow_ahead.py
"""

from __future__ import annotations

from pathlib import Path
import random

import pytest
import srccut

SOURCE = Path(__file__).resolve().parents[5] / "runtime/gfx/vk/mem/vk_mem_shadow.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef int PlatMutex, PlatCond;
typedef struct { uint8_t stouched; uint64_t tseen, ssub, sfence; } PoolRec;
static PlatMutex touch_lock;
static PlatCond touch_cv;
static PoolRec **stouch, **slate, **sbatch, pools[26];
static int nstouch, cstouch, nslate, cslate, cbatch, shadow_live = 1, early_mode = 1, ahead_knob;
static uint64_t rec;
#define plat_mutex_lock(m) ((void)(m))
#define plat_mutex_unlock(m) ((void)(m))
#define plat_cond_signal(c) ((void)(c))
#define RT_KNOB_ON(k) (k)
#define rt_knob(name, def) ahead_knob
#define rt_fatal(...) abort()
static uint64_t vk_exec_recording_fence(void) { return rec; }
static void vk_mem_grow(void **p, int *cap, size_t size) {
    *cap = *cap ? *cap * 2 : 4;
    *p = realloc(*p, (size_t)*cap * size);
}
int touch_waker(void);
void touch_signal(int waker);
#include "ahead.inc"
static void synced(PoolRec *r, uint64_t f) { r->ssub = f, r->stouched = 0; }

// argv[1]: MKW_SHADOW_AHEAD; argv[2]: a script. '(' a large submission begins, '[' a small one; a letter: the recording
// resolves that pool; 'E' the early thread takes a pool; '.' a part is sent; ')' the submission's last part.
int main(int argc, char **argv) {
    (void)argc;
    ahead_knob = atoi(argv[1]);
    uint32_t used = 0;
    int bad = 0;
    for (const char *s = argv[2]; *s; s++) {
        if (*s == '(' || *s == '[') {
            rec++, used = 0;
            if (*s == '(') vk_mem_shadow_ahead(rec);
        } else if (*s >= 'a') {
            PoolRec *r = &pools[*s - 'a'];
            if (r->stouched != 1) shadow_touch(r);   // as vk_mem_resolve asks
            used |= 1u << (*s - 'a');
        } else if (*s == 'E' && nstouch) {
            PoolRec *r = stouch[--nstouch];
            printf("e%c ", (char)('a' + (r - pools)));
            synced(r, r->sfence);
        } else if (*s == '.' || *s == ')') {
            vk_mem_shadow_part(*s == '.');
            int n = touched_take();
            for (int i = 0; i < n; i++) printf("%c", (char)('a' + (sbatch[i] - pools)));
            printf("%c ", *s);
            for (int i = 0; i < n; i++) synced(sbatch[i], rec);
            vk_mem_shadow_part(0);
            for (int i = 0; i < 26; i++) bad += (used >> i & 1) && pools[i].ssub != rec;
            if (*s == ')') {
                bad += nstouch + nslate;
                for (int i = 0; i < 26; i++) bad += pools[i].stouched != 0;
            }
        }
    }
    printf("bad %d\n", bad);
}
"""


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory):
    cut = srccut.between(SOURCE, "static uint64_t ahead_fence;", "// vk_pool_fini, after the pool left the index")
    cut += srccut.function(SOURCE, "static int touched_take(")
    exe = srccut.build(tmp_path_factory.mktemp("ahead"), HARNESS, {"ahead.inc": cut}, flags=("-std=gnu11", "-Wall"))
    return lambda script, on=1: srccut.run(exe, str(on), script).stdout.strip()


def test_expected_pools_go_to_the_early_thread_in_the_order_of_use(run) -> None:
    assert run("(abc) (EEE)") == "abc) ea eb ec ) bad 0"


def test_a_part_leaves_the_pools_only_expected(run) -> None:
    # b is used by the first part, c by the second, a not at all: the last sync takes it
    assert run("(abc) (b.c.)") == "abc) b. c. a) bad 0"
    assert run("(abc) (b.c.)", on=0) == "abc) b. c. ) bad 0"


def test_a_pool_no_longer_used_is_not_expected_twice(run) -> None:
    assert run("(ab) (a) (a)").split(") ")[2:] == ["a", "bad 0"]


def test_a_small_submission_changes_nothing(run) -> None:
    # it takes all it used, and the next large one still expects a and b
    assert run("(ab) [cb) (a.b)") == "ab) cb) a. b) bad 0"


def test_whatever_the_order_a_used_pool_is_synced_before_its_part(run) -> None:
    rng = random.Random(30)
    for _ in range(400):
        script = ""
        for _ in range(rng.randint(2, 6)):
            script += rng.choice("((([") + "".join(rng.choice("abcdefghhEEE..") for _ in range(rng.randint(0, 20))) + ")"
        for on in (0, 1):
            out = run(script, on)
            assert out.endswith("bad 0"), f"{script}: {out}"
