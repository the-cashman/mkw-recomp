// Linux implementation of platform.h, time, locks and condition variables (the parts: linux_int.h).
#ifndef _GNU_SOURCE   // build.py passes it on Linux
#define _GNU_SOURCE
#endif
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/fs.h>
#include <linux/futex.h>
#include <linux/userfaultfd.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <spawn.h>
#include <execinfo.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <SDL3/SDL_clipboard.h>

#include "platform.h"
#include "linux_int.h"

// ---- time

uint64_t plat_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

uint64_t plat_counter(void) { return plat_now_ns(); }
uint64_t plat_counter_hz(void) { return 1000000000u; }

// The timer slack (50 us by default) is how late the kernel may wake a sleeping thread to batch wakeups. New threads
// inherit it from the thread that creates them.
void plat_timer_1ms(void) { prctl(PR_SET_TIMERSLACK, 1000ul, 0, 0, 0); }

// clock_nanosleep wakes within the timer slack (50 us by default) of its deadline; the last PLAT_SPIN_NS are spent
// yielding so the deadline is met closely, as on Windows.
#define PLAT_SPIN_NS 100000u

void plat_sleep_ns(uint64_t ns) {
    uint64_t end = plat_now_ns() + ns;
    if (ns > PLAT_SPIN_NS) {
        uint64_t at = end - PLAT_SPIN_NS;
        struct timespec ts = {(time_t)(at / 1000000000u), (long)(at % 1000000000u)};
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR) {}
    }
    while (plat_now_ns() < end) sched_yield();
}

void plat_wait_ns(uint64_t ns) {
    struct timespec ts = {(time_t)(ns / 1000000000u), (long)(ns % 1000000000u)};
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
}

void plat_sleep_ms(uint32_t ms) {
    struct timespec ts = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000000};
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
}

// ---- locks: a reader-writer lock in one 32-bit word, zero when free.
// bit 31: a writer holds it; bit 30: some thread sleeps on the word; bits 0-29: readers holding it.
// A thread that cannot take the lock sets the sleeper bit and waits on the futex; every release that finds the bit
// clears it and wakes all sleepers, which retry (and set it again if they still cannot get in). Readers do not enter
// while the sleeper bit is set, so a waiting writer is not starved by a stream of readers.

#define LK_W 0x80000000u
#define LK_S 0x40000000u
#define LK_R 0x3fffffffu
#define LK_SPINS 64
static __thread uint32_t lk_patience;   // ns past LK_SPINS (plat_lock_patience)
void plat_lock_patience(uint32_t us) { lk_patience = us * 1000; }

// Past LK_SPINS: 1 to spin on, 0 to sleep. until: when to sleep, 0 not set yet; the clock is asked every 16 pauses.
static int lk_spin_on(int spin, uint64_t *until) {
    if (!lk_patience) return 0;
    if (!*until) *until = plat_now_ns() + lk_patience;
    else if (!(spin & 15) && plat_now_ns() >= *until) return *until = 0, 0;   // awake again it has the time once more
    return 1;
}

static long futex(volatile uint32_t *w, int op, uint32_t val, const struct timespec *ts) {
    return syscall(SYS_futex, w, op | FUTEX_PRIVATE_FLAG, val, ts, NULL, 0);
}

static inline volatile uint32_t *lk(PlatMutex *m) { return (volatile uint32_t *)&m->p; }

// Sets the sleeper bit on s and sleeps while the word still equals the result.
static void lk_sleep(volatile uint32_t *w, uint32_t s) {
    if (!(s & LK_S) && !__atomic_compare_exchange_n(w, &s, s | LK_S, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return;
    futex(w, FUTEX_WAIT, s | LK_S, NULL);
}

static void lk_wake(volatile uint32_t *w) {
    __atomic_fetch_and(w, ~LK_S, __ATOMIC_RELAXED);
    futex(w, FUTEX_WAKE, INT_MAX, NULL);
}

void plat_mutex_init(PlatMutex *m) { m->p = 0; }

int plat_mutex_trylock(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
    while (!(s & (LK_W | LK_R)))
        if (__atomic_compare_exchange_n(w, &s, s | LK_W, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return 1;
    return 0;
}

// MKW_LOCK_PROF=1: time from finding a lock taken to getting it, per lock, for plat_lock_report (which locks the
// replay waits on: its recording spent 25-30 % of its wall time off the CPU, rt-k0/rt-k1). Off: one load per contention.
// Also how long a holder kept a lock that some thread slept waiting for, per the holder's caller: the waits name who
// waited, not which section to shorten (shadow_lock's ~1 ms waits at the fence, aq-on2, 06/11/2026).
#define LP_N 512
typedef struct { volatile uintptr_t a, ra, lk; volatile int64_t ns, n; } LpEnt;   // a: key of (lock, caller)
static LpEnt lp[LP_N], lp_hold[LP_N];
static int lp_on = -1;

// The locks this thread holds exclusively since MKW_LOCK_PROF found its first contention, with when and by whom.
#define LH_DEPTH 16
static __thread struct { const void *m; uintptr_t ra; uint64_t t; } lh[LH_DEPTH];
static __thread int nlh;

static uint64_t lp_begin(void) {
    if (lp_on < 0) {
        const char *e = getenv("MKW_LOCK_PROF");
        lp_on = e && *e && *e != '0';
    }
    return lp_on ? plat_now_ns() : 0;
}

static void lp_add(LpEnt *lp, const void *m, uint64_t t0, uintptr_t ra) {
    uintptr_t a = (uintptr_t)m, key = a ^ ra * 0x9E3779B97F4A7C15ull;
    uint64_t d = plat_now_ns() - t0;
    for (uint32_t i = (uint32_t)((key >> 3) * 0x9E3779B1u) % LP_N, k = 0; k < LP_N; k++, i = (i + 1) % LP_N) {
        uintptr_t cur = __atomic_load_n(&lp[i].a, __ATOMIC_RELAXED);
        if (!cur && __atomic_compare_exchange_n(&lp[i].a, &cur, key, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            cur = key, lp[i].ra = ra, lp[i].lk = a;
        if (cur == key && lp[i].ra == ra) {
            __atomic_fetch_add(&lp[i].ns, (int64_t)d, __ATOMIC_RELAXED), __atomic_fetch_add(&lp[i].n, 1, __ATOMIC_RELAXED);
            return;
        }
    }
}

// MKW_LOCK_LOG=<file> (with MKW_LOCK_PROF=1): a line for each wait of LL_NS or more (W) and for each exclusive hold as long that a
// thread slept through (H): its end in CLOCK_MONOTONIC ns, its length, the thread, the lock, and the calls that led to it, as
// offsets from the executable, to look up in its symbols. Which section held the lock, not only who took it.
#define LL_NS 20000
// The calls only on the runtime's own threads ("vk ..."), others give their direct caller: the game's run on stacks of their own,
// which backtrace() cannot read (a crash in the unwinder, chain-lkmoo, 30/12/2026).
static int ll_unwinds(void) {
    static __thread int known;   // 1 yes, 2 no
    char n[16] = "";
    if (!known) known = !prctl(PR_GET_NAME, n, 0, 0, 0) && !strncmp(n, "vk ", 3) ? 1 : 2;
    return known == 1;
}
static void ll_note(char kind, const void *m, uint64_t len, uintptr_t ra) {
    static int fd = -2;
    int f = __atomic_load_n(&fd, __ATOMIC_ACQUIRE);
    if (f == -2) {
        const char *e = getenv("MKW_LOCK_LOG");
        int none = -2, o = e && *e ? open(e, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644) : -1;
        if (__atomic_compare_exchange_n(&fd, &none, o, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) f = o;
        else if (f = none, o >= 0) close(o);
    }
    if (f < 0) return;
    void *at[14];
    char b[400];
    uintptr_t base = plat_exe_base();
    int n = ll_unwinds() ? backtrace(at, 14) : 0;
    int k = snprintf(b, sizeof b, "%c\t%llu\t%llu\t%ld\t%lx", kind, (unsigned long long)plat_now_ns(),
                     (unsigned long long)len, (long)syscall(SYS_gettid), (unsigned long)((uintptr_t)m - base));
    if (n <= 2) k += snprintf(b + k, sizeof b - (size_t)k, "\t%lx", (unsigned long)(ra - base));
    for (int i = 2; i < n && k < (int)sizeof b - 24; i++) k += snprintf(b + k, sizeof b - (size_t)k, "\t%lx", (unsigned long)((uintptr_t)at[i] - base));
    b[k++] = '\n';
    if (write(f, b, (size_t)k) != k) return;   // a diagnosis: a full disk loses lines
}

static void lh_push(const void *m, uintptr_t ra) {
    if (nlh == LH_DEPTH) memmove(lh, lh + 1, sizeof lh - sizeof *lh), nlh--;   // one released by another thread
    lh[nlh].m = m, lh[nlh].ra = ra, lh[nlh++].t = plat_now_ns();
}

static void lp_waited(const void *m, uint64_t t0, uintptr_t ra) {
    uint64_t len = plat_now_ns() - t0;
    lp_add(lp, m, t0, ra);
    if (len >= LL_NS) ll_note('W', m, len, ra);
}

static void lh_pop(const void *m, int slept) {
    for (int i = nlh - 1; i >= 0; i--)
        if (lh[i].m == m) {
            if (slept) {
                uint64_t len = plat_now_ns() - lh[i].t;
                lp_add(lp_hold, m, lh[i].t, lh[i].ra);
                if (len >= LL_NS) ll_note('H', m, len, lh[i].ra);
            }
            lh[i] = lh[--nlh];
            return;
        }
}

int plat_lock_report(int holds, char *buf, int size) {
    LpEnt *t = holds ? lp_hold : lp;
    int k = 0;
    for (int top = 0; top < 10; top++) {   // the ten longest waits since the last report, then reset
        int best = -1;
        for (int i = 0; i < LP_N; i++)
            if (t[i].a && t[i].ns > 0 && (best < 0 || t[i].ns > t[best].ns)) best = i;
        if (best < 0) break;
        if (k < size)
            k += snprintf(buf + k, (size_t)(size - k), "%s exe+%#lx from exe+%#lx %.1f ms (%lld)", top ? ";" : "",
                          (unsigned long)(t[best].lk - plat_exe_base()), (unsigned long)(t[best].ra - plat_exe_base()),
                          t[best].ns / 1e6, (long long)t[best].n);
        t[best].ns = -t[best].ns;   // taken; restored to zero below
    }
    for (int i = 0; i < LP_N; i++) t[i].ns = 0, t[i].n = 0;
    return k;
}

static inline __attribute__((always_inline)) void lock_at(PlatMutex *m, uintptr_t ra) {
    volatile uint32_t *w = lk(m);
    uint64_t t0 = 0, until = 0;
    for (int spin = 0;; spin++) {
        uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
        if (!(s & (LK_W | LK_R))) {
            if (__atomic_compare_exchange_n(w, &s, s | LK_W, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
                if (t0) lp_waited(m, t0, ra);
                if (lp_on > 0) lh_push(m, ra);
                return;
            }
            continue;
        }
        if (!spin) t0 = lp_begin();
        if (spin < LK_SPINS || lk_spin_on(spin, &until)) plat_pause();
        else lk_sleep(w, s);
    }
}

void plat_mutex_lock(PlatMutex *m) { lock_at(m, (uintptr_t)__builtin_return_address(0)); }
void plat_mutex_lock_from(PlatMutex *m, uintptr_t ra) { lock_at(m, ra); }

void plat_mutex_unlock(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_fetch_and(w, ~LK_W, __ATOMIC_RELEASE);
    if (lp_on > 0) lh_pop(m, (s & LK_S) != 0);
    if (s & LK_S) lk_wake(w);
}

int plat_mutex_trylock_shared(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
    while (!(s & (LK_W | LK_S)))
        if (__atomic_compare_exchange_n(w, &s, s + 1, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return 1;
    return 0;
}

void plat_mutex_lock_shared(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint64_t t0 = 0, until = 0;
    for (int spin = 0;; spin++) {
        uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
        if (!(s & (LK_W | LK_S))) {
            if (__atomic_compare_exchange_n(w, &s, s + 1, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
                if (t0) lp_waited(m, t0, (uintptr_t)__builtin_return_address(0));
                return;
            }
            continue;
        }
        if (!spin) t0 = lp_begin();
        if (spin < LK_SPINS || lk_spin_on(spin, &until)) plat_pause();
        else lk_sleep(w, s);
    }
}

void plat_mutex_unlock_shared(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_sub_fetch(w, 1, __ATOMIC_RELEASE);
    if (!(s & LK_R) && (s & LK_S)) lk_wake(w);
}

// ---- condition variables: a sequence number in the first 32 bits. A waiter reads it before releasing the lock and
// sleeps only while it is unchanged, so a signal between the release and the sleep is not lost. The upper 32 bits count
// the threads waiting, so a signal can see that nobody does (plat_cond_quiet). A waiter counts itself with the lock still
// held, in the step that reads the sequence number: who changes what it waits for under that lock and signals after sees it. A
// signal is one step on the word, the last touch of it where nobody waits: the object may go with the wait's return.

_Static_assert(sizeof(PlatCond) == 8 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "a sequence number and a count");
#define CV_ONE (1ull << 32)
static int cv_quiet;
void plat_cond_quiet(int on) { __atomic_store_n(&cv_quiet, on, __ATOMIC_RELAXED); }

static inline volatile uint32_t *cv(PlatCond *c) { return (volatile uint32_t *)&c->p; }
static inline uint64_t cv_add(PlatCond *c, uint64_t n) { return __atomic_fetch_add((uint64_t *)&c->p, n, __ATOMIC_SEQ_CST); }

static void cv_wake(PlatCond *c, int n) {
    uint64_t was = cv_add(c, 1);
    if (was >> 32 || !__atomic_load_n(&cv_quiet, __ATOMIC_RELAXED)) futex(cv(c), FUTEX_WAKE, (uint32_t)n, NULL);
}

void plat_cond_init(PlatCond *c) { c->p = 0; }

void plat_cond_wait(PlatCond *c, PlatMutex *m) {
    uint32_t seq = (uint32_t)cv_add(c, CV_ONE);
    plat_mutex_unlock(m);
    futex(cv(c), FUTEX_WAIT, seq, NULL);
    cv_add(c, -CV_ONE);
    plat_mutex_lock(m);
}

int plat_cond_wait_ns(PlatCond *c, PlatMutex *m, uint64_t ns) {
    uint32_t seq = (uint32_t)cv_add(c, CV_ONE);
    struct timespec ts = {(time_t)(ns / 1000000000u), (long)(ns % 1000000000u)};
    plat_mutex_unlock(m);
    long r = futex(cv(c), FUTEX_WAIT, seq, &ts);
    int timed_out = r == -1 && errno == ETIMEDOUT;
    cv_add(c, -CV_ONE);
    plat_mutex_lock(m);
    return !timed_out;
}

void plat_cond_signal(PlatCond *c) { cv_wake(c, 1); }

void plat_cond_broadcast(PlatCond *c) { cv_wake(c, INT_MAX); }

