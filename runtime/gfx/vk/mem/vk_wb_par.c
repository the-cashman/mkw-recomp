// MKW_WB_PAR=N (default 4 with 6 or more physical cores, else 0; "ab": 4 threads in the B blocks): the fence's
// write-backs on N threads besides the completion thread. Only shadow storage (Linux) and pools whose import failed
// write back, so elsewhere the threads are never started. The default follows the in-run A/Bs and their inverted twins
// on an i7-14700F with an RX 6700 XT (RADV, Linux, 21/11/2026): 4 players -2.07 / -1.68 ms a frame (~30 ms), 2 players
// -0.05 / -1.00 (near the 60 fps cap), 1 player 0 (at the cap); RTX 3090 Linux, 3-4 players, -1.6 to -2.1 ms (#641).
// Off below 6 cores: on a Steam Deck's 4 the threads would take the game's CPU (not measured). MKW_REPLAY_PAR, off
// there too until its 4-core runs (08/12/2026), could not settle this one: those ran on Windows, which never writes
// back.
// Before a fence's waiters are released the completion thread writes back what the GPU wrote into guest memory
// (cb_done -> vk_gpu_written -> merge_back): in a 3-player race ~600 ranges and ~23 MiB a frame, 3.2 of the 3.7 ms
// between the GPU reaching the value and the game being released (MKW_WB_CENSUS, MKW_TRACE_TL; RTX 3090, Core Ultra 7
// 270K Plus, Linux, 19/11/2026, #641), nearly all of it comparing bytes the GPU did not change, on the frame's critical path while every other frame thread
// waits. vk_wb_par runs fn(ctx, i) for i in [0, n) on the caller and the pool and returns when all are done; inside an item
// it runs serially, except in one of vk_wb_par_nest: a job opened there takes the helpers that have nothing left to do.
// Used by the submission's ranges (vk_exec_cb.c) and by merge_back (slices of one large range).
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "platform/platform.h"

#define WP_MAX 16
#define WP_SPIN_NS 200000ull   // a worker polls this long for the next job before it sleeps: a fence's callbacks follow
                               // each other within a millisecond, and a futex wake costs 20-100 us each time

typedef struct WpJob {
    void (*fn)(void *, int);
    void *ctx;
    int n, level;            // level: wp_level of a thread running its items
    volatile int32_t next;
    int32_t active;          // helpers inside this job (changed under wp_lock)
    struct WpJob *below;     // wp_lock: the jobs open now, the newest first
} WpJob;

static PlatMutex wp_lock = PLAT_MUTEX_INIT, wp_call = PLAT_MUTEX_INIT;
static PlatCond wp_work = PLAT_COND_INIT, wp_idle = PLAT_COND_INIT;
static WpJob *wp_top;       // wp_lock
static uint32_t wp_ver;     // jobs opened so far: written under wp_lock, polled without it by spinning helpers
static int wp_asleep;       // wp_lock: helpers waiting on wp_work
static int wp_threads = -1, wp_ab;
// 0 outside, 1 in an item that may open a job of its own (vk_wb_par_nest), 2 in any other
static _Thread_local int wp_level;
static volatile int64_t wp_jobs, wp_items, wp_ns;

static void wp_drain(WpJob *j) {
    int was = wp_level;
    wp_level = j->level;
    for (int i; (i = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED)) < j->n;) j->fn(j->ctx, i);
    wp_level = was;
}

static void wp_main(void *arg) {
    (void)arg;
    plat_mutex_lock(&wp_lock);
    for (;;) {
        uint32_t ver = wp_ver;
        WpJob *j = wp_top;   // the newest with items left: slices of a large range before the next range
        while (j && __atomic_load_n(&j->next, __ATOMIC_RELAXED) >= j->n) j = j->below;
        if (j) {
            __atomic_store_n(&j->active, j->active + 1, __ATOMIC_RELAXED);
            plat_mutex_unlock(&wp_lock);
            wp_drain(j);
            plat_mutex_lock(&wp_lock);
            __atomic_store_n(&j->active, j->active - 1, __ATOMIC_RELEASE);
            if (!j->active) plat_cond_broadcast(&wp_idle);   // (its caller needs wp_lock to go on: j stands)
            continue;
        }
        plat_mutex_unlock(&wp_lock);
        uint64_t t0 = plat_now_ns();
        while (__atomic_load_n(&wp_ver, __ATOMIC_RELAXED) == ver && plat_now_ns() - t0 < WP_SPIN_NS) plat_pause();
        plat_mutex_lock(&wp_lock);
        if (wp_ver == ver) wp_asleep++, plat_cond_wait(&wp_work, &wp_lock), wp_asleep--;
    }
}

int vk_wb_par_threads(void) {
    if (wp_threads >= 0) return wp_ab && !rt_ab() ? 0 : wp_threads;
    plat_mutex_lock(&wp_lock);
    if (wp_threads < 0) {
        const char *e = cfg_get("MKW_WB_PAR");
        wp_ab = e && !strcmp(e, "ab");
        uint64_t all, first;
        int n = wp_ab ? 4 : e && *e ? atoi(e) : plat_cpu_cores(&all, &first) >= 6 ? 4 : 0, ok = 0;
        if (n > WP_MAX) n = WP_MAX;
        for (int i = 0; i < n; i++) ok += plat_thread_spawn(wp_main, NULL, "vk wb par", 0);
        if (n > 0) rt_log("vk: fence write-backs on %d threads besides the completion thread%s (MKW_WB_PAR)", ok,
                          wp_ab ? " in the B blocks" : "");
        wp_threads = ok;
    }
    plat_mutex_unlock(&wp_lock);
    return wp_ab && !rt_ab() ? 0 : wp_threads;
}

int vk_wb_par_inside(void) { return wp_level == 2; }

static void wp_run(int n, void (*fn)(void *, int), void *ctx, int level) {
    WpJob j = {.fn = fn, .ctx = ctx, .n = n, .level = level};
    plat_mutex_lock(&wp_lock);
    j.below = wp_top, wp_top = &j;
    __atomic_store_n(&wp_ver, wp_ver + 1, __ATOMIC_RELAXED);
    if (wp_asleep) plat_cond_broadcast(&wp_work);
    plat_mutex_unlock(&wp_lock);
    wp_drain(&j);
    for (int i = 0; i < 1000 && __atomic_load_n(&j.active, __ATOMIC_ACQUIRE); i++) plat_pause();   // the last items end soon
    plat_mutex_lock(&wp_lock);
    while (j.active) plat_cond_wait(&wp_idle, &wp_lock);
    WpJob **p = &wp_top;
    while (*p != &j) p = &(*p)->below;
    *p = j.below;   // no helper is in it, and none enters: it has no items left
    plat_mutex_unlock(&wp_lock);
}

static void wp_par(int n, void (*fn)(void *, int), void *ctx, int level) {
    if (n < 2 || wp_level == 2 || vk_wb_par_threads() <= 0 || (!wp_level && !plat_mutex_trylock(&wp_call))) {
        for (int i = 0; i < n; i++) fn(ctx, i);
        return;
    }
    if (wp_level) {   // from an item of vk_wb_par_nest, which holds wp_call's turn
        wp_run(n, fn, ctx, 2);
        return;
    }
    uint64_t t0 = plat_now_ns();
    wp_run(n, fn, ctx, level);
    plat_mutex_unlock(&wp_call);
    int64_t jobs = __atomic_add_fetch(&wp_jobs, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&wp_items, n, __ATOMIC_RELAXED);
    __atomic_fetch_add(&wp_ns, (int64_t)(plat_now_ns() - t0), __ATOMIC_RELAXED);
    if (jobs % 20000 == 0)
        rt_log("vk: write-backs in parallel: 20000 jobs, %.1f items each, %.1f us each (MKW_WB_PAR)",
               (double)__atomic_exchange_n(&wp_items, 0, __ATOMIC_RELAXED) / 20000.0,
               (double)__atomic_exchange_n(&wp_ns, 0, __ATOMIC_RELAXED) / 20000.0 / 1e3);
}

void vk_wb_par(int n, void (*fn)(void *, int), void *ctx) { wp_par(n, fn, ctx, 2); }
void vk_wb_par_nest(int n, void (*fn)(void *, int), void *ctx) { wp_par(n, fn, ctx, 1); }
