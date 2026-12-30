"""The ranges a submission's bindings leave in the snapshot's list (runtime/gfx/vk/mem/vk_usnap.c collect_add), cut from
the source and fed scripted bindings:

- each range once, in the order of its first binding, however often it is bound (MKW_USNAP_DEDUP, 27/12/2026: ~39,000
  bindings of ~3,200 regions in a four-player race submission were all sorted and merged); with 0 every binding stays.
- the table that remembers them is not cleared between submissions: a range of the submission before, or one whose place
  the list has given to another, is added again.
- nothing is lost with more ranges than the table has places: the list holds the same set as without the switch.
- collected on several threads (MKW_USNAP_COLLECT_PAR) a recording with jumps and nested calls leaves the same set of ranges as
  the serial walk, each once; one with few ops is collected on the calling thread alone.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_usnap_collect.py
"""

from __future__ import annotations

import random
import subprocess
from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_usnap.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define ALIGN 256u
#define MAX_RANGE (256u << 10)
typedef struct { uint64_t lo, hi; } Rng;
typedef struct { Rng *r; int n, cap; } RngVec;
static void *grow(void *p, int *cap, size_t size) {
    *cap = *cap ? *cap * 2 : 4;
    return realloc(p, size * (size_t)*cap);
}
static int rt_knob(const char *name, const char *def) {
    (void)name;
    return atoi(getenv("MKW_USNAP_DEDUP") ? getenv("MKW_USNAP_DEDUP") : def);
}
#define RT_KNOB_ON(m) ((m) == 1)

#include "collect.inc"

int main(void) {   // "addr size" lines; addr 0: the next submission
    RngVec v = {0};
    unsigned long long a, n;
    while (scanf("%llu %llu", &a, &n) == 2) {
        if (a) {
            collect_add(&v, a, n);
            continue;
        }
        for (int i = 0; i < v.n; i++) printf("%llu-%llu ", (unsigned long long)v.r[i].lo, (unsigned long long)v.r[i].hi);
        printf("\n");
        v.n = 0;
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut = "#define SEEN_BITS 12\n" + "".join(srccut.function(SOURCE, f"static void {f}(") + "\n" for f in ("range_add", "collect_add"))
    return srccut.build(tmp_path_factory.mktemp("collect"), HARNESS, {"collect.inc": cut})


def collect(exe: Path, *submissions: list[tuple[int, int]]) -> list[list[str]]:
    script = "".join("".join(f"{a} {n}\n" for a, n in s) + "0 0\n" for s in submissions)
    r = subprocess.run([str(exe)], input=script, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return [line.split() for line in r.stdout.splitlines()]


def test_each_range_once_in_order(exe: Path) -> None:
    a, b = (0x10010, 0x40), (0x20000, 0x100)
    assert collect(exe, [a, b, a, a, b]) == [["65536-65616", "131072-131328"]]
    assert collect(exe, [a, (0x10010, 0x80)]) == [["65536-65616", "65536-65680"]]  # another size: another range


def test_every_binding_with_the_switch_off(exe: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MKW_USNAP_DEDUP", "0")
    assert collect(exe, [(0x10000, 256)] * 3) == [["65536-65792"] * 3]


def test_nothing_remembered_from_the_submission_before(exe: Path) -> None:
    a, b = (0x10000, 256), (0x20000, 256)
    assert collect(exe, [a, b], [b, a], [a]) == [
        ["65536-65792", "131072-131328"], ["131072-131328", "65536-65792"], ["65536-65792"],
    ]


def test_the_same_set_with_more_ranges_than_the_table_holds(exe: Path) -> None:
    rnd = random.Random(1)
    binds = [((rnd.randrange(1, 9000)) * 256, rnd.choice((64, 256, 4096, 1 << 20))) for _ in range(40000)]
    got = collect(exe, binds)[0]
    want = {f"{a}-{a + min(n, 256 << 10)}" for a, n in binds}
    assert set(got) == want
    assert len(got) < len(binds)


PAR_HARNESS = HARNESS.split('#include "collect.inc"')[0] + r"""
#include <pthread.h>
#include <string.h>
enum { OP_BEGIN, OP_END, OP_JUMP, OP_CALL, OP_BIND_UBO, OP_OTHER, OP_COUNT_ };
#define CALL_DEPTH 16
typedef struct { uint32_t op, size; } op_hdr;
typedef struct { uint64_t target; } p_jump;
typedef struct { uint64_t addr, size; } Bind;
static const op_hdr *nvn_op_first(uint64_t handle) { return (const op_hdr *)(uintptr_t)handle; }
static const op_hdr *nvn_op_next(const op_hdr *h) { return (const op_hdr *)(const void *)((const uint8_t *)h + h->size); }
static const void *nvn_op_payload(const op_hdr *h) { return h + 1; }
#define rt_fatal(...) (fprintf(stderr, __VA_ARGS__), exit(3))
static int jobs;
typedef void TexParFn(void *ctx, uint32_t k);
static int tex_par_threads(void) { return 5; }
typedef struct { TexParFn *fn; uint32_t k; } Job;
static void *job(void *p) { Job *j = p; j->fn(NULL, j->k); return NULL; }
static void tex_par_for(uint32_t n, TexParFn *fn, void *ctx) {   // each slice on a thread of its own
    (void)ctx;
    pthread_t t[16];
    Job j[16];
    jobs = (int)n;
    for (uint32_t k = 0; k < n; k++) j[k] = (Job){fn, k}, pthread_create(&t[k], NULL, job, &j[k]);
    for (uint32_t k = 0; k < n; k++) pthread_join(t[k], NULL);
}

#include "par.inc"

static uint64_t rnd = 1;
static uint32_t next(uint32_t n) { rnd = rnd * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(rnd >> 33) % n; }
static uint8_t *at;
static void put(uint32_t op, const void *a, uint32_t n) {
    op_hdr h = {op, (uint32_t)sizeof h + n};
    memcpy(at, &h, sizeof h);
    if (n) memcpy(at + sizeof h, a, n);
    at += h.size;
}
static uint64_t recording(int ops, int depth) {   // its ops in pieces of memory joined by jumps, some of them calls
    uint8_t *mem = malloc((size_t)ops * 64 + 4096), *start = mem;
    at = mem;
    put(OP_BEGIN, NULL, 0);
    for (int i = 0; i < ops; i++) {
        uint32_t k = next(400);
        if (k == 0) {
            uint8_t *to = at + 64;   // a gap no walk may read
            memset(at + 16, 0xff, 48);
            put(OP_JUMP, &(p_jump){(uint64_t)(uintptr_t)to}, sizeof(p_jump));
            at = to;
        } else if (k == 1 && depth < 3) {
            uint8_t *keep = at;
            uint64_t sub = recording((int)next(300), depth + 1);
            at = keep;
            put(OP_CALL, &(p_jump){sub}, sizeof(p_jump));
        } else if (k < 200) {
            put(OP_BIND_UBO, &(Bind){0x100000 + 256ull * next(3000), 64u << next(8)}, sizeof(Bind));
        } else {
            put(OP_OTHER, NULL, 0);
        }
    }
    put(OP_END, NULL, 0);
    return (uint64_t)(uintptr_t)start;
}
static int cmp(const void *a, const void *b) {
    const Rng *x = a, *y = b;
    return x->lo != y->lo ? (x->lo < y->lo ? -1 : 1) : x->hi != y->hi ? (x->hi < y->hi ? -1 : 1) : 0;
}
static int uniq(RngVec *v) {
    qsort(v->r, (size_t)v->n, sizeof *v->r, cmp);
    int n = 0;
    for (int i = 0; i < v->n; i++)
        if (!n || cmp(&v->r[n - 1], &v->r[i])) v->r[n++] = v->r[i];
    return n;
}

int main(int argc, char **argv) {   // the ops of each recording of one submission
    uint64_t h[8] = {0};
    int n = 0;
    for (int i = 1; i < argc; i++) h[n++] = atoi(argv[i]) ? recording(atoi(argv[i]), 0) : 0;
    RngVec a = {0}, b = {0};
    for (int i = 0; i < n; i++)
        if (h[i]) usnap_collect(&a, nvn_op_first(h[i]), 0);
    for (int round = 0; round < 2; round++) b.n = 0, collect_par(&b, h, n);   // again: what it kept from before counts for nothing
    int got = b.n, na = uniq(&a), nb = uniq(&b);
    printf("%s slices %d ranges %s ops %llu\n", na == nb && !memcmp(a.r, b.r, sizeof *a.r * (size_t)na) ? "same" : "different", jobs,
           na == 0 ? "none" : got <= 2 * nb ? "once" : "repeated", (unsigned long long)CP.ops);
    return 0;
}
"""


@pytest.fixture(scope="module")
def par(tmp_path_factory: pytest.TempPathFactory) -> Path:
    text = SOURCE.read_text(encoding="utf-8")
    split = text[text.index("#define PIECE_OPS") : text.index("static int by_lo(")]
    op = "static void collect_op(RngVec *v, uint32_t op, const void *a) {\n    const Bind *b = a;\n    if (op == OP_BIND_UBO) collect_add(v, b->addr, b->size);\n}\n"
    cut = "#define SEEN_BITS 12\n" + "".join(srccut.function(SOURCE, f"static void {f}(") + "\n" for f in ("range_add", "collect_add"))
    cut += op + srccut.function(SOURCE, "void usnap_collect(") + "\n" + split
    return srccut.build(tmp_path_factory.mktemp("par"), PAR_HARNESS, {"par.inc": cut})


@pytest.mark.parametrize("ops", [(40000,), (9000, 0, 30000, 5), (11000,), (3000,), (0,)])
def test_several_threads_collect_the_same_set(par: Path, ops: tuple[int, ...]) -> None:
    r = subprocess.run([str(par), *map(str, ops)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    word, _, slices, _, many, _, total = r.stdout.split()
    assert word == "same" and many != "repeated", r.stdout
    want = min(5, int(total) // 6000)  # the 5 threads of the model, PAR_OPS ops a slice; under two slices no thread is asked
    assert int(slices) == (want if want >= 2 else 0), r.stdout
