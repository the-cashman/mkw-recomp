"""A replay chunk's new texture made without the texture lock (MKW_TEX_APART; runtime/gfx/vk/tex/vk_tex_apart.c), the real file
over a small texture cache, with real threads:

- six threads that look up the same slots at random, slots registered again meanwhile: every lookup gets the texture its
  slot held, no key has two entries, no texture is made twice at a time, and the locks are free while one is made;
- two that need the same new texture: one makes it, the other waits for it and makes nothing;
- a creation or a staging buffer that fails, and storage without a write watch, leave the texture to the caller, which
  makes it with the lock as before; nothing is left behind;
- not touched: an address with a live entry or with the GPU's bytes, the button icon sheet, lookups outside a chunk, and
  with the lock held twice.

Built plain and, where the compiler has it, with the thread sanitizer.

Usage: uv run pytest tests/runtime/gfx/vk/tex/test_vk_tex_apart.py
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

import srccut

SOURCE = srccut.ROOT / "runtime/gfx/vk/tex/vk_tex_apart.c"

HARNESS = r"""
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
typedef pthread_mutex_t PlatMutex;
typedef pthread_cond_t PlatCond;
#define PLAT_COND_INIT PTHREAD_COND_INITIALIZER
#define plat_cond_wait pthread_cond_wait
#define plat_cond_broadcast pthread_cond_broadcast
#define rt_log(...) ((void)0)
#define RT_KNOB_ON(m) (m)
#define VK_ASTC_CHECK 3
#define NVN_TEXTURE_TARGET_BUFFER 9
#define NVN_TEXTURE_FLAGS_SPARSE 4
#define PERF_CNT_TEX_NEW 0
#define perf_count(x) ((void)(x))
typedef struct { uint32_t target, samples, flags, linear, format, width, height; } nvn_texdesc;
typedef struct { nvn_texdesc d; struct { uint64_t size; } L; void *mem; int what; } tex_t;
typedef struct { uint64_t addr; int what; } TexKey;
typedef struct { int image; uint8_t mirrored, gpu_owned; } VkTexImage;
typedef struct Tex { VkTexImage pub; TexKey key; tex_t t; struct Tex *next_at; uint32_t wgen, checked, seen; uint8_t uploaded, released, gpu_dirty; int alloc; void *gpu_base; } Tex;
typedef struct { Tex *v[4096]; int by; } nvn_hmap;
static PlatMutex tex_lock = PTHREAD_MUTEX_INITIALIZER, slots_lock = PTHREAD_MUTEX_INITIALIZER;
static __thread int tex_excl_depth, tex_pf_thread, tex_pf_failed, in_chunk;
static void lock(void) { if (!tex_excl_depth++) pthread_mutex_lock(&tex_lock); }
static void unlock(void) { if (!--tex_excl_depth) pthread_mutex_unlock(&tex_lock); }
static void lock_slots(void) { pthread_mutex_lock(&slots_lock); }
static void unlock_slots(void) { pthread_mutex_unlock(&slots_lock); }
static nvn_hmap by_key = {.by = 0}, by_addr = {.by = 1};
static int cell(const nvn_hmap *m, const void *k) {
    const TexKey *q = k;
    return m->by ? (int)(*(const uint64_t *)k >> 12) % 4096 : ((int)(q->addr >> 12) * 7 + q->what * 977) % 4096;
}
static void *nvn_hm_get(nvn_hmap *m, const void *k) {
    Tex *e = m->v[cell(m, k)];
    if (!e) return NULL;
    return (m->by ? e->key.addr == *(const uint64_t *)k : !memcmp(&e->key.addr, k, 8) && e->key.what == ((const TexKey *)k)->what) ? e : NULL;
}
static void nvn_hm_put(nvn_hmap *m, const void *k, Tex *e) { m->v[cell(m, k)] = e; }
static uint64_t plat_now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static int rt_knob(const char *n, const char *d) { (void)n, (void)d; return 1; }
static int vk_astc_mode(void) { return 0; }
static int vk_texpre_on(void) { return 0; }
static int vk_exec_in_chunk(void) { return in_chunk; }
static int vk_guard_on(void) { return 0; }
static int nvn_tex_is_linear(const nvn_texdesc *d) { return (int)d->linear; }
static int nvn_gpu_only(uint64_t a) { return a >> 40 != 0; }
static int tex_mirrored(const tex_t *t) { (void)t; return 1; }
static int tex_alias = 1, untracked, fail_create, fail_staging;
static uint32_t submit_epoch = 5;
static void make_key(const tex_t *t, TexKey *k) { memset(k, 0, sizeof *k); k->addr = (uint64_t)(uintptr_t)t->mem, k->what = t->what; }
static int vk_mem_changed_snap(uint64_t a, uint64_t n, uint32_t s, uint32_t e, uint32_t *now) { (void)a, (void)n, (void)s, (void)e; *now = 42; return untracked ? -1 : 0; }
static int busy, most, made_n, images, freed, held_bad, twice;
static int making_now[128];   // by storage address: the slots' 64
static Tex *create_tex(const tex_t *t, const TexKey *k, int defer) {
    (void)defer;
    if (tex_pf_thread && tex_excl_depth) __atomic_add_fetch(&held_bad, 1, __ATOMIC_RELAXED);
    int c = (int)(k->addr >> 12) % 128;
    if (__atomic_add_fetch(&making_now[c], 1, __ATOMIC_ACQ_REL) > 1) __atomic_add_fetch(&twice, 1, __ATOMIC_RELAXED);
    int b = __atomic_add_fetch(&busy, 1, __ATOMIC_ACQ_REL), m = __atomic_load_n(&most, __ATOMIC_RELAXED);
    while (b > m && !__atomic_compare_exchange_n(&most, &m, b, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {}
    usleep(200);
    __atomic_sub_fetch(&busy, 1, __ATOMIC_ACQ_REL), __atomic_sub_fetch(&making_now[c], 1, __ATOMIC_ACQ_REL);
    if (tex_pf_thread && fail_create) return NULL;
    Tex *e = calloc(1, sizeof *e);
    e->key = *k, e->t = *t, e->pub.mirrored = 1, e->pub.image = __atomic_add_fetch(&images, 1, __ATOMIC_RELAXED);
    return e;
}
static void upload_first(Tex *e) {
    if (tex_pf_thread && fail_staging) { tex_pf_failed = 1; return; }
    e->uploaded = 1, __atomic_add_fetch(&made_n, 1, __ATOMIC_RELAXED);
}
static void tex_gen_bump(uint64_t a) { (void)a; }
static void destroy_idle(Tex *e) { by_key.v[cell(&by_key, &e->key)] = NULL, by_addr.v[cell(&by_addr, &e->key.addr)] = NULL; free(e); __atomic_add_fetch(&freed, 1, __ATOMIC_RELAXED); }
static void tex_twin_destroy(Tex *e) { (void)e; }
static int glyphs_may_be(int format, uint32_t w, uint32_t h) { return format == 37 && w == 1024 && h == 1024; }
static void tex_defer_image(const Tex *e) { (void)e; __atomic_add_fetch(&freed, 1, __ATOMIC_RELAXED); }
#include "apart.inc"

#define SLOTS 64
static tex_t slots[SLOTS];
static int by_lock;   // made by the caller, with the lock
static tex_t tex_at(int addr, int what) {
    return (tex_t){.d = {.samples = 1}, .L = {4096}, .mem = (void *)(uintptr_t)((uint64_t)(addr + 1) << 12), .what = what};
}
static int lookup(int id, int *want) {   // vk_texture_by_id_locked's order: what the slot holds at the end is what is found
    lock(), lock_slots();
    for (int i = 0; i < 2 && tex_apart(&slots[id]); i++) {}
    TexKey k;
    make_key(&slots[id], &k);
    Tex *e = nvn_hm_get(&by_key, &k);
    if (!e) {
        Tex *old = nvn_hm_get(&by_addr, &k.addr);
        if (old) destroy_idle(old);
        e = create_tex(&slots[id], &k, 0);
        upload_first(e);
        nvn_hm_put(&by_addr, &k.addr, e), nvn_hm_put(&by_key, &k, e);
        __atomic_add_fetch(&by_lock, 1, __ATOMIC_RELAXED);
    }
    *want = slots[id].what;
    int got = e->uploaded ? e->t.what : -1;
    unlock_slots(), unlock();
    return got;
}
static int wrong, spun;   // spun: slots registered again by the game's thread; the lookups go on until there were enough
static void *chunk(void *arg) {
    unsigned r = (unsigned)(uintptr_t)arg * 7919u + 1;
    in_chunk = 1;
    for (int i = 0; i < 400 || (i < 400000 && __atomic_load_n(&spun, __ATOMIC_RELAXED) <= 40); i++) {
        r = r * 1103515245u + 12345u;
        if (r >> 27 == 0) usleep(100);   // the game's thread gets the lock too
        int want, got = lookup((int)(r >> 16) % SLOTS, &want);
        if (got != want) __atomic_add_fetch(&wrong, 1, __ATOMIC_RELAXED);
    }
    return NULL;
}
static int stop;
static void *game(void *arg) {   // registers other textures at the slots' addresses; what was there is released
    (void)arg;
    int what = 1000;
    while (!__atomic_load_n(&stop, __ATOMIC_ACQUIRE)) {
        int id = what * 13 % SLOTS;
        lock(), lock_slots();
        uint64_t a = (uint64_t)(uintptr_t)slots[id].mem;
        if (making_at(a) < 0) {   // (the game frees storage only once nothing uses it)
            Tex *e = nvn_hm_get(&by_addr, &a);
            if (e) e->released = 1, by_key.v[cell(&by_key, &e->key)] = NULL;
            slots[id] = tex_at(id, what % 900 + 100);
            __atomic_add_fetch(&spun, 1, __ATOMIC_RELAXED);
        }
        unlock_slots(), unlock();
        what++;
        usleep(150);
    }
    return NULL;
}
static void *one(void *arg) { int want; in_chunk = 1; return (void *)(intptr_t)(lookup((int)(intptr_t)arg, &want) == want); }
int main(int argc, char **argv) {
    (void)argc;
    const char *c = argv[1];
    for (int i = 0; i < SLOTS; i++) slots[i] = tex_at(i, i);
    pthread_t t[7];
    int want;
    if (!strcmp(c, "stress")) {
        for (int i = 0; i < 6; i++) pthread_create(&t[i], NULL, chunk, (void *)(uintptr_t)(i + 1));
        pthread_create(&t[6], NULL, game, NULL);
        for (int i = 0; i < 6; i++) pthread_join(t[i], NULL);
        __atomic_store_n(&stop, 1, __ATOMIC_RELEASE);
        pthread_join(t[6], NULL);
        int left = 0;
        for (int i = 0; i < MAKERS; i++) left += making[i] != 0;
        printf("wrong %d twice %d with the lock held %d side by side %d registered again %d left %d\n", wrong, twice, held_bad, most > 1,
               spun > 20, left);
    } else if (!strcmp(c, "same")) {
        for (int i = 0; i < 4; i++) pthread_create(&t[i], NULL, one, (void *)(intptr_t)7);
        int ok = 0;
        for (int i = 0; i < 4; i++) { void *r; pthread_join(t[i], &r); ok += r != NULL; }
        printf("right %d made %d images %d by the lock %d\n", ok, made_n, images, by_lock);
    } else {
        in_chunk = strcmp(c, "outside") != 0;
        fail_create = !strcmp(c, "create"), fail_staging = !strcmp(c, "staging"), untracked = !strcmp(c, "untracked");
        if (!strcmp(c, "live") || !strcmp(c, "gpu") || !strcmp(c, "released")) {
            Tex *e = calloc(1, sizeof *e);
            e->key = (TexKey){(uint64_t)(uintptr_t)slots[3].mem, 77};
            e->released = strcmp(c, "live") != 0, e->gpu_dirty = !strcmp(c, "gpu");
            nvn_hm_put(&by_addr, &e->key.addr, e);
        }
        if (!strcmp(c, "sheet")) slots[3].d.format = 37, slots[3].d.width = slots[3].d.height = 1024;
        if (!strcmp(c, "twice")) lock();
        int got = lookup(3, &want);
        printf("right %d by the lock %d images %d freed %d back %d\n", got == want, by_lock, images, freed, (int)n_back);
    }
    return 0;
}
"""


@pytest.fixture(scope="module", params=["plain", "tsan"])
def exe(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    if os.name == "nt":
        pytest.skip("pthreads")
    text = SOURCE.read_text(encoding="utf-8")
    cut = text[text.index("#define MAKERS") :]
    flags = ("-std=gnu11", "-O1", "-g", "-Wall", "-Wno-unused-function", "-pthread")
    if request.param == "tsan":
        flags += ("-fsanitize=thread",)
    try:
        exe = srccut.build(tmp_path_factory.mktemp("apart"), HARNESS, {"apart.inc": cut}, flags=flags)
    except AssertionError, subprocess.CalledProcessError:
        if request.param == "tsan":
            pytest.skip("no thread sanitizer")
        raise
    if request.param == "tsan" and subprocess.run([str(exe), "outside"], capture_output=True, check=False).returncode:
        pytest.skip("the thread sanitizer does not run here")
    return exe


@pytest.mark.parametrize(
    ("case", "says"),
    [
        ("stress", "wrong 0 twice 0 with the lock held 0 side by side 1 registered again 1 left 0"),
        ("same", "right 4 made 1 images 1 by the lock 0"),
        ("released", "right 1 by the lock 0 images 1 freed 1 back 0"),  # what was released there goes
        ("live", "right 1 by the lock 1 images 1 freed 1 back 0"),
        ("gpu", "right 1 by the lock 1 images 1 freed 1 back 0"),
        ("sheet", "right 1 by the lock 1 images 1 freed 0 back 0"),
        ("outside", "right 1 by the lock 1 images 1 freed 0 back 0"),
        ("twice", "right 1 by the lock 1 images 1 freed 0 back 0"),
        ("create", "right 1 by the lock 1 images 1 freed 0 back 2"),
        ("staging", "right 1 by the lock 1 images 3 freed 2 back 2"),
        ("untracked", "right 1 by the lock 1 images 1 freed 0 back 2"),
    ],
)
def test_a_texture_made_apart(exe: Path, case: str, says: str) -> None:
    r = subprocess.run([str(exe), case], capture_output=True, text=True, timeout=120, check=False)
    assert (r.returncode, r.stdout.strip()) == (0, says), r.stderr[-3000:]
