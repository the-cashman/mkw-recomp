"""The write-back pool (runtime/gfx/vk/mem/vk_wb_par.c), the whole file on real threads with pthread locks:

- vk_wb_par runs each item once and returns when all are done; inside an item another vk_wb_par runs on that thread alone.
- in an item of vk_wb_par_nest a vk_wb_par opens a job of its own: each of its items runs once, all before it returns, idle
  helpers join in, and one level further down it is serial.
- jobs asked for by two threads at once are both done whole.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_wb_par.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_wb_par.c"

HARNESS = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef pthread_mutex_t PlatMutex;
typedef pthread_cond_t PlatCond;
#define PLAT_MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
#define PLAT_COND_INIT PTHREAD_COND_INITIALIZER
static void plat_mutex_lock(PlatMutex *m) { pthread_mutex_lock(m); }
static void plat_mutex_unlock(PlatMutex *m) { pthread_mutex_unlock(m); }
static int plat_mutex_trylock(PlatMutex *m) { return !pthread_mutex_trylock(m); }
static void plat_cond_wait(PlatCond *c, PlatMutex *m) { pthread_cond_wait(c, m); }
static void plat_cond_broadcast(PlatCond *c) { pthread_cond_broadcast(c); }
static void plat_pause(void) {}
static uint64_t plat_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
typedef struct { void (*fn)(void *); void *arg; } Start;
static void *begin(void *p) { Start s = *(Start *)p; free(p); s.fn(s.arg); return NULL; }
static int plat_thread_spawn(void (*fn)(void *), void *arg, const char *name, size_t stack) {
    (void)name, (void)stack;
    Start *s = malloc(sizeof *s);
    *s = (Start){fn, arg};
    pthread_t t;
    return !pthread_create(&t, NULL, begin, s) && !pthread_detach(t);
}
static int plat_cpu_cores(uint64_t *all, uint64_t *first) { *all = *first = 255; return 8; }
static const char *cfg_get(const char *k) { (void)k; return "3"; }
static int rt_ab(void) { return 0; }
#define rt_log(...) ((void)0)

#include "wb_par.inc"

#define N 40
#define M 24
static int outer[N], inner[N][M], deep[N][M], wrong, joined;
static _Thread_local int me;
static int ids;
static int self(void) { return me ? me : (me = __atomic_add_fetch(&ids, 1, __ATOMIC_RELAXED)); }
typedef struct { int i, by; } Ctx;
static void third(void *c, int k) { __atomic_fetch_add(&((int *)c)[k], 1, __ATOMIC_RELAXED); }
static void leaf(void *c, int k) {
    const Ctx *x = c;
    __atomic_fetch_add(&inner[x->i][k], 1, __ATOMIC_RELAXED);
    if (self() != x->by) __atomic_store_n(&joined, 1, __ATOMIC_RELAXED);
    if (!vk_wb_par_inside()) __atomic_store_n(&wrong, 1, __ATOMIC_RELAXED);
    int by[2] = {0};
    vk_wb_par(2, third, by);   // serial here
    __atomic_fetch_add(&deep[x->i][k], by[0] + by[1], __ATOMIC_RELAXED);
    for (volatile int s = 0; s < 400; s++) {}
}
static void range(void *c, int i) {
    (void)c;
    if (vk_wb_par_inside()) __atomic_store_n(&wrong, 2, __ATOMIC_RELAXED);
    Ctx x = {i, self()};
    if (i % 3 == 0) {
        int before = __atomic_load_n(&inner[i][M - 1], __ATOMIC_RELAXED);
        vk_wb_par(M, leaf, &x);
        for (int k = 0; k < M; k++)
            if (__atomic_load_n(&inner[i][k], __ATOMIC_RELAXED) != before + 1) __atomic_store_n(&wrong, 3, __ATOMIC_RELAXED);
    }
    __atomic_fetch_add(&outer[i], 1, __ATOMIC_RELAXED);
}
static void plain(void *c, int i) {
    if (!vk_wb_par_inside()) __atomic_store_n(&wrong, 4, __ATOMIC_RELAXED);
    __atomic_fetch_add(&((int *)c)[i], 1, __ATOMIC_RELAXED);
}
static void *other(void *p) {   // a second caller meanwhile
    int *hits = p;
    for (int r = 0; r < 2000; r++) {
        int by[8] = {0};
        for (int i = 0; i < 8; i++) by[i] = 0;
        vk_wb_par(1, third, by);
        hits[0] += by[0];
    }
    return NULL;
}

int main(int argc, char **argv) {
    (void)argc;
    int rounds = atoi(argv[1]), flat[N] = {0}, side[1] = {0};
    pthread_t t;
    pthread_create(&t, NULL, other, side);
    for (int r = 0; r < rounds; r++) {
        vk_wb_par_nest(N, range, NULL);
        vk_wb_par(N, plain, flat);
        if (r % 50 == 0) nanosleep(&(struct timespec){0, 400000}, NULL);   // past WP_SPIN_NS: the helpers sleep
    }
    pthread_join(t, NULL);
    for (int i = 0; i < N; i++) {
        if (outer[i] != rounds || flat[i] != rounds) wrong = 5;
        for (int k = 0; k < M; k++)
            if (inner[i][k] != (i % 3 ? 0 : rounds) || deep[i][k] != 2 * inner[i][k]) wrong = 6;
    }
    if (vk_wb_par_inside() || side[0] != 2000) wrong = 7;
    printf("wrong %d joined %d\n", wrong, joined);
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    body = SOURCE.read_text(encoding="utf-8").split('#include "platform/platform.h"', 1)[1]
    cuts = {"wb_par.inc": body}
    return srccut.build(tmp_path_factory.mktemp("wb_par"), HARNESS, cuts, flags=("-std=gnu11", "-O1", "-Wall", "-Werror", "-pthread"))


def test_each_item_once_and_before_the_return(exe: Path) -> None:
    r = srccut.run(exe, "3000")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[:2] == ["wrong", "0"]
    assert r.stdout.split()[3] == "1"  # idle helpers took part in a job opened within an item
