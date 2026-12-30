"""The locks and condition variables of runtime/platform/linux_sync.c, cut from the source and run on real threads and futexes:

- a lock keeps writers alone and readers apart from them, with or without the patience of plat_lock_patience.
- a thread with patience left spins on a taken lock and makes no futex wait; without any it sleeps, and with any it does in the
  end, so none burns a processor for long.
- with plat_cond_quiet a signal nobody waits for makes no system call; with a waiter it makes one, and no wake is lost in a
  ping-pong of two threads, with a timed wait too.
- the count of waiters is back at zero when all have left, also after a wait that timed out.
- MKW_LOCK_LOG names each long wait and the hold a thread slept through, with their lengths, threads and calls.

Usage: uv run pytest tests/runtime/platform/test_linux_sync.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import srccut

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="futexes")

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "runtime/platform/linux_sync.c"

HARNESS = r"""
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

typedef struct { void *p; } PlatMutex;
typedef struct { void *p; } PlatCond;
static int pauses;
static inline void plat_pause(void) {
    __atomic_fetch_add(&pauses, 1, __ATOMIC_RELAXED);
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}
static uint64_t plat_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static uintptr_t plat_exe_base(void) { return 0; }
static int waits, wakes;   // futex calls
static long counted(long nr, volatile uint32_t *w, int op, uint32_t val, const struct timespec *ts, void *a, int b) {
    __atomic_fetch_add((op & 127) == FUTEX_WAIT ? &waits : &wakes, 1, __ATOMIC_RELAXED);
    return syscall(nr, w, op, val, ts, a, b);
}
#define SYSCALL_OF(_1, _2, _3, _4, _5, _6, _7, f, ...) f
#define syscall(...) SYSCALL_OF(__VA_ARGS__, counted, x, x, x, x, x, (syscall), )(__VA_ARGS__)
#include "sync.inc"
#undef syscall

static PlatMutex m;
static PlatCond c;
static int patient;
static long shared, turn, readers;
static int bad;
static void *writer(void *arg) {
    (void)arg;
    if (patient) plat_lock_patience(20);
    for (int i = 0; i < 40000; i++) {
        plat_mutex_lock(&m);
        long v = shared;
        if (__atomic_load_n(&readers, __ATOMIC_RELAXED)) bad = 1;
        for (volatile int k = 0; k < 20; k++) {}
        shared = v + 1;
        plat_mutex_unlock(&m);
    }
    return NULL;
}
static void *reader(void *arg) {
    (void)arg;
    if (patient) plat_lock_patience(20);
    for (int i = 0; i < 40000; i++) {
        plat_mutex_lock_shared(&m);
        __atomic_fetch_add(&readers, 1, __ATOMIC_RELAXED);
        long v = shared;
        for (volatile int k = 0; k < 10; k++) {}
        if (v != shared) bad = 2;
        __atomic_fetch_sub(&readers, 1, __ATOMIC_RELAXED);
        plat_mutex_unlock_shared(&m);
    }
    return NULL;
}
static int timed;
static void *pong(void *arg) {   // two threads hand turn to each other
    long me = (long)arg;
    for (int i = 0; i < 60000; i++) {
        plat_mutex_lock(&m);
        while (turn % 2 != me) {
            if (!timed) plat_cond_wait(&c, &m);
            else if (!plat_cond_wait_ns(&c, &m, 2000000000ull)) bad = 3;   // 2 s: a wake was lost
        }
        turn++;
        plat_mutex_unlock(&m);
        plat_cond_signal(&c);
    }
    return NULL;
}
static uint64_t hold_ns;
static int held, until_sleep;
static void *holder(void *arg) {   // lets go hold_ns after the other thread slept, or spun 5,000 times: no guess when it came
    (void)arg;
    plat_mutex_lock(&m);
    __atomic_store_n(&held, 1, __ATOMIC_RELEASE);
    uint64_t t = plat_now_ns();
    while (until_sleep ? !__atomic_load_n(&waits, __ATOMIC_RELAXED) : __atomic_load_n(&pauses, __ATOMIC_RELAXED) < 5000)
        if (plat_now_ns() - t > 5000000000ull) exit(5);
    t = plat_now_ns();
    while (plat_now_ns() - t < hold_ns) {}
    plat_mutex_unlock(&m);
    return NULL;
}

int main(int argc, char **argv) {
    (void)argc;
    pthread_t t[4];
    const char *what = argv[1], *name = getenv("THREADS");   // the threads made here have it too
    if (name) prctl(PR_SET_NAME, name, 0, 0, 0);
    patient = atoi(argv[2]), plat_cond_quiet(atoi(argv[2]));
    if (!strcmp(what, "lock")) {
        for (int i = 0; i < 4; i++) pthread_create(&t[i], NULL, i < 2 ? writer : reader, NULL);
        for (int i = 0; i < 4; i++) pthread_join(t[i], NULL);
        printf("%ld %d %d\n", shared, bad, m.p == 0);
    } else if (!strcmp(what, "held")) {   // how many of 200 takes slept: patience in us, held until "sleep" or "spin" and ns more
        plat_lock_patience((uint32_t)atoi(argv[2]));
        until_sleep = !strcmp(argv[3], "sleep"), hold_ns = strtoull(argv[4], NULL, 10);
        int slept = 0;
        for (int i = 0; i < 200; i++) {
            held = 0, waits = 0, pauses = 0;
            pthread_create(&t[0], NULL, holder, NULL);
            while (!__atomic_load_n(&held, __ATOMIC_ACQUIRE)) {}
            plat_mutex_lock(&m);
            plat_mutex_unlock(&m);
            slept += waits > 0;
            pthread_join(t[0], NULL);
        }
        printf("%d\n", slept);
    } else if (!strcmp(what, "pong")) {
        timed = atoi(argv[3]);
        for (long i = 0; i < 2; i++) pthread_create(&t[i], NULL, pong, (void *)i);
        for (int i = 0; i < 2; i++) pthread_join(t[i], NULL);
        printf("%ld %d %d\n", turn, bad, (int)((uint64_t)(uintptr_t)c.p >> 32));
    } else {   // alone: signals nobody waits for, a wait that times out, signals again
        for (int i = 0; i < 100; i++) plat_cond_signal(&c), plat_cond_broadcast(&c);
        int before = wakes;
        plat_mutex_lock(&m);
        int in_time = plat_cond_wait_ns(&c, &m, 1000000);
        plat_mutex_unlock(&m);
        plat_cond_signal(&c);
        printf("%d %d %d\n", before, in_time, wakes - before);
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    text = SOURCE.read_text(encoding="utf-8")
    end = "void plat_cond_broadcast("
    cut = text[text.index("#define LK_W") : text.index(end)] + srccut.function(SOURCE, end)
    flags = ("-std=gnu11", "-O2", "-Wall", "-Werror", "-Wno-unused-function", "-pthread")
    return srccut.build(tmp_path_factory.mktemp("sync"), HARNESS, {"sync.inc": cut}, flags=flags)


def out(exe: Path, *args: str) -> list[int]:
    r = srccut.run(exe, *args)
    assert r.returncode == 0, r.stderr
    return [int(x) for x in r.stdout.split()]


@pytest.mark.parametrize("patient", ["0", "1"])
def test_writers_alone_and_readers_apart(exe: Path, patient: str) -> None:
    assert out(exe, "lock", patient) == [80000, 0, 1]


def test_a_patient_thread_spins_and_any_thread_sleeps_in_the_end(exe: Path) -> None:
    assert out(exe, "held", "0", "sleep", "0") == [200]  # impatient: asleep long before 5,000 pauses
    assert out(exe, "held", "4000000", "spin", "0") == [0]  # its patience not used up: it spins until the lock is free
    assert out(exe, "held", "200", "sleep", "0") == [200]  # past its patience: asleep, not spinning for ever


@pytest.mark.parametrize("quiet", ["0", "1"])
@pytest.mark.parametrize("timed", ["0", "1"])
def test_no_wake_is_lost(exe: Path, quiet: str, timed: str) -> None:
    assert out(exe, "pong", quiet, timed) == [120000, 0, 0]


def test_a_signal_nobody_waits_for(exe: Path) -> None:
    assert out(exe, "alone", "0") == [200, 0, 1]
    assert out(exe, "alone", "1") == [0, 0, 0]  # the wait that timed out no longer counts


@pytest.mark.parametrize("threads", ["vk test", "g:Main"])
def test_the_log_of_long_waits_and_holds(exe: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: str) -> None:
    log = tmp_path / "locks.out"
    monkeypatch.setenv("THREADS", threads)
    monkeypatch.setenv("MKW_LOCK_PROF", "1")
    monkeypatch.setenv("MKW_LOCK_LOG", str(log))
    assert out(exe, "held", "0", "sleep", "300000") == [200]
    rows = [line.split("\t") for line in log.read_text().splitlines()]
    waits, holds = ([r for r in rows if r[0] == kind] for kind in "WH")
    assert (len(waits), len(holds)) == (200, 199)  # the first hold is not known: the profile starts with a contention
    assert len({r[4] for r in rows}) == 1  # one lock
    assert {r[3] for r in waits}.isdisjoint({r[3] for r in holds})  # the waiter and the holders
    calls = {len(r) - 5 for r in rows}
    assert min(calls) > 1 if threads == "vk test" else calls == {1}  # a game thread's stack is not unwound
    assert min(int(r[2]) for r in holds) >= 300000


def test_no_log_without_the_switch(exe: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MKW_LOCK_LOG", str(tmp_path / "locks.out"))
    out(exe, "held", "0", "sleep", "300000")
    assert not (tmp_path / "locks.out").exists()
