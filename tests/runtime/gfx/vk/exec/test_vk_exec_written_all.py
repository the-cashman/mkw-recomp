"""The written ranges of a submission as one job (runtime/gfx/vk/exec/vk_exec_cb.c vk_exec_written_all, MKW_WB_JOIN), cut from the
source with the pool replaced by a loop that names each item:

- every owned range is written back once; those another thread's list owns are left out.
- ranges that overlap are one item, in the order of the lists; no two items share a byte.
- items of 64 KiB or more come first, the largest first; a submission with little to compare opens no job.

Usage: uv run pytest tests/runtime/gfx/vk/exec/test_vk_exec_written_all.py
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/exec/vk_exec_cb.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t addr, size; int own; } Range;
typedef struct { Range *r; int n, c; } Written;
static void *grow(void *p, int *cap, size_t elem) {
    *cap = *cap ? *cap * 2 : 8;
    return realloc(p, elem * (size_t)*cap);
}
static void vk_gpu_written(uint64_t addr, uint64_t size) { printf(" %llu+%llu", (unsigned long long)addr, (unsigned long long)size); }
static void vk_wb_par_nest(int n, void (*fn)(void *, int), void *ctx) {
    printf("job");
    for (int i = 0; i < n; i++) printf(" |"), fn(ctx, i);
}

#include "all.inc"

int main(int argc, char **argv) {   // "addr+size" owned, "addr-size" another's, "/" the next thread's list
    for (int round = 0; round < 2; round++) {   // again: nothing is left from the submission before
        void *w[8];
        int n = 0;
        Written *cur = w[n++] = calloc(1, sizeof *cur);
        for (int i = 1; i < argc; i++) {
            if (*argv[i] == '/') {
                cur = w[n++] = calloc(1, sizeof *cur);
                continue;
            }
            char *e;
            uint64_t a = strtoull(argv[i], &e, 10);
            if (cur->n == cur->c) cur->r = grow(cur->r, &cur->c, sizeof *cur->r);
            cur->r[cur->n++] = (Range){a, strtoull(e + 1, NULL, 10), *e == '+'};
        }
        vk_exec_written_all(w, n);
        printf("\n");
    }
    return 0;
}
"""

K = 1024


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    text = SOURCE.read_text(encoding="utf-8")
    cut = text[text.index("typedef struct { uint64_t lo, hi; int seq; } Item;") : text.index("static void cb_done(void *arg)")]
    return srccut.build(tmp_path_factory.mktemp("all"), HARNESS, {"all.inc": cut}, flags=("-std=gnu11", "-Wall", "-Werror"))


def run(exe: Path, *lists: list[str]) -> tuple[bool, list[list[tuple[int, int]]]]:
    args = [a for k, one in enumerate(lists) for a in ([*(["/"] if k else []), *one])]
    r = srccut.run(exe, *args)
    assert r.returncode == 0, r.stderr
    first, again = r.stdout.splitlines()
    assert first == again
    job = first.startswith("job")
    items = first.removeprefix("job").split("|")[1:] if job else [first]
    pairs = [[(int(a), int(n)) for a, n in (x.split("+") for x in item.split())] for item in items]
    return job, pairs


def test_large_first_and_overlaps_in_their_order(exe: Path) -> None:
    job, items = run(exe, ["0+4096", f"{8192 * K}+{300 * K}", "5000-100"], [f"{1024 * K}+{700 * K}", "9000+512"],
                     [f"{1000 * K}+{64 * K}", f"{8192 * K}+256"])
    assert job
    assert items == [
        [(1024 * K, 700 * K), (1000 * K, 64 * K)],  # they overlap: the second list's before the third's
        [(8192 * K, 300 * K), (8192 * K, 256)],
        [(0, 4096)],
        [(9000, 512)],
    ]


def test_a_little_needs_no_job(exe: Path) -> None:
    assert run(exe, ["4096+100"], ["0+100"]) == (False, [[(0, 100), (4096, 100)]])


@pytest.mark.parametrize("seed", range(6))
def test_each_owned_range_once_and_no_byte_in_two_items(exe: Path, seed: int) -> None:
    rnd = random.Random(seed)
    lists = [[f"{rnd.randrange(0, 1 << 24)}{rnd.choice('+++-')}{rnd.choice((16, 4096, 70000, 1 << 20))}"
              for _ in range(rnd.randrange(1, 40))] for _ in range(4)]
    _, items = run(exe, *lists)
    owned = [tuple(map(int, r.split("+"))) for one in lists for r in one if "+" in r]
    assert sorted(p for item in items for p in item) == sorted(owned)
    spans = sorted((min(a for a, _ in i), max(a + n for a, n in i)) for i in items)
    assert all(x[1] <= y[0] for x, y in zip(spans, spans[1:], strict=False))
    for item in items:  # in the order of the lists
        at = [owned.index(p) for p in item]
        assert at == sorted(at)
    sizes = [sum(n for _, n in i) for i in items]
    large = [s for s in sizes if s >= 64 * K]
    assert sizes[: len(large)] == sorted(large, reverse=True)
