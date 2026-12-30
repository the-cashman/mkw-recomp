"""The early shadow thread's wake-ups (runtime/gfx/vk/mem/vk_mem_shadow.c shadow_touch, touch_waker, touch_signal, early_main;
MKW_TOUCH_WAKE), cut from the real source and run on real threads: four recording threads use pools for the first time while
the early thread takes them. Its wait has no timeout here (50 ms in the game, which would hide it), so a wake-up lost
leaves pools on the list for good. It is signalled once a sleep at most; with the switch off at each first use.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_mem_shadow_wake.py
"""

from __future__ import annotations

from pathlib import Path

import pytest
import srccut

SOURCE = Path(__file__).resolve().parents[5] / "runtime/gfx/vk/mem/vk_mem_shadow.c"

HARNESS = r"""
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
typedef pthread_mutex_t PlatMutex;
typedef pthread_cond_t PlatCond;
typedef struct { uint8_t stouched; uint64_t ssub, sfence; } PoolRec;
#define N 64
static PoolRec pools[N];
static PlatMutex touch_lock = PTHREAD_MUTEX_INITIALIZER, shadow_lock = PTHREAD_MUTEX_INITIALIZER;
static PlatCond touch_cv = PTHREAD_COND_INITIALIZER;
static PoolRec **stouch, **slate;
static int nstouch, cstouch, nslate, cslate, early_mode = 1, knob, n_want;
static int32_t want_new, sync_wants;
static uint64_t sync_fence, vk_replay_submit, s_early, s_t_early, rec = 1, signals, sleeps, synced;
#define plat_mutex_lock(m) pthread_mutex_lock(m)
#define plat_mutex_unlock(m) pthread_mutex_unlock(m)
#define plat_cond_signal(c) (__atomic_fetch_add(&signals, 1, __ATOMIC_RELAXED), pthread_cond_signal(c))
#define plat_cond_wait_ms(c, m, ms) (sleeps++, pthread_cond_wait(c, m))
#define RT_KNOB_ON(k) (k)
#define rt_knob(name, def) knob
#define qpc() 0ull
#define ahead_note(r, f) ((void)(r))
#define sdone_drain() ((void)0)
#define spend_take() ((void)0)
#define early_bases() ((void)0)
static uint64_t vk_exec_recording_fence(void) { return __atomic_load_n(&rec, __ATOMIC_RELAXED); }
static void vk_mem_grow(void **p, int *cap, size_t size) {
    *cap = *cap ? *cap * 2 : 4;
    if (!(*p = realloc(*p, (size_t)*cap * size))) abort();
}
static void sync_pools(PoolRec **rs, int n, uint64_t fence, uint64_t sub) {
    (void)n, (void)sub;
    __atomic_store_n(&rs[0]->ssub, fence, __ATOMIC_RELAXED);
    plat_mutex_lock(&touch_lock);
    rs[0]->stouched = 0;
    plat_mutex_unlock(&touch_lock);
    synced++;
}
#include "wake.inc"
static void *early(void *a) { early_main(a); return NULL; }
static void *recorder(void *a) {
    uint64_t x = (uint64_t)(uintptr_t)a * 0x9E3779B97F4A7C15ull | 1;
    for (int i = 0; i < 60000; i++) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        PoolRec *r = &pools[x % N];
        if (__atomic_load_n(&r->stouched, __ATOMIC_RELAXED) != 1) shadow_touch(r);
        if (!(x >> 20 & 63)) __atomic_fetch_add(&rec, 1, __ATOMIC_RELAXED);   // the next submission
        if (!(x >> 26 & 255)) nanosleep(&(struct timespec){0, 20000}, NULL);   // the early thread gets to sleep
    }
    return NULL;
}
int main(int argc, char **argv) {
    (void)argc;
    knob = atoi(argv[1]);
    pthread_t e, t[4];
    pthread_create(&e, NULL, early, NULL);
    for (uintptr_t i = 0; i < 4; i++) pthread_create(&t[i], NULL, recorder, (void *)(i + 1));
    for (int i = 0; i < 4; i++) pthread_join(t[i], NULL);
    int left = 1;
    for (int ms = 0; ms < 4000 && left; ms++) {   // everything on the list is taken, or nobody was woken for it
        plat_mutex_lock(&touch_lock);
        left = nstouch;
        plat_mutex_unlock(&touch_lock);
        if (left) nanosleep(&(struct timespec){0, 1000000}, NULL);
    }
    plat_mutex_lock(&touch_lock);
    printf("left %d, synced %s, slept %s, signals %s\n", left, synced > 1000 ? "many" : "few", sleeps > 20 ? "often" : "rarely",
           signals <= sleeps ? "at most one a sleep" : "more");
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut = srccut.between(SOURCE, "static int early_sleeps;", "// vk_pool_fini, after the pool left the index")
    cut += srccut.function(SOURCE, "static void early_main(")
    return srccut.build(tmp_path_factory.mktemp("wake"), HARNESS, {"wake.inc": cut}, flags=("-std=gnu11", "-O2", "-pthread"))


def test_no_wake_up_is_lost(exe: Path) -> None:
    for _ in range(5):
        assert srccut.run(exe, "1").stdout.strip() == "left 0, synced many, slept often, signals at most one a sleep"


def test_off_as_before(exe: Path) -> None:
    assert srccut.run(exe, "0").stdout.strip() == "left 0, synced many, slept often, signals more"
