// Submission, fences and the completion thread of the Vulkan back end.
// One timeline semaphore (VkCtx.timeline) orders everything: each submission records its command handles into a
// primary command buffer (vk_exec_record) and signals the next timeline value, which is the NVN fence value
// the front end hands to syncs. The completion thread waits on the timeline and, in submit order, runs the CPU side
// effects queued for each value (event writes, counter reports, sync state), then frees the memory and texture objects whose users
// completed. A value counts as done only after its side effects ran, so a guest woken by fence_wait sees them.
//
// The submission shape (one timeline value per submission, signalled at ALL_COMMANDS, vkWaitSemaphores for waits, a
// failed wait treated as a lost device) follows LAS Recomp runtime/nvn/vulkan/exec.c:39-110, 355-397
// (https://github.com/peiikai/LASRecomp @ da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai).
// Side effects written after GPU completion, as MacNativeGames does: games/totk/third_party/d2r_gfx/gfx/nvn/hle_nvn.c:7-9
// (https://github.com/ly05010419/MacNativeGames @ b75be8cfa704df3701e86130c8ced268e79d6b11, MIT, Copyright (c) 2026
// jhaizhou; origin d2r-mobile).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gfx.h"
#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "prof.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_gpu_sim.h"
#include "vk_sync_ts.h"
#include "platform/platform.h"

#define WEAK __attribute__((weak))

typedef struct { uint64_t fence; void (*fn)(void *); void *arg; int kind; } Pending;   // kind: VkCompletionEnt.game
typedef struct { VkCommandBuffer cb; uint64_t fence; } CmdSlot;   // reusable once the timeline reached fence

static PlatMutex start_lock = PLAT_MUTEX_INIT;
static int started;
static PlatThread *completion_thread;

// Submissions: one at a time, so timeline values are signalled in the order they are handed out.
static PlatMutex sub_lock = PLAT_MUTEX_INIT;
static VkCommandPool cmd_pool;
static CmdSlot *slots;
static int nslots;
static int cur_slot;          // the slot vk_sync_submit records into now (an index: take_slot may move slots)
static uint64_t cur_fence;    // the value of the submission being recorded
// Every vkQueueSubmit2 here (a part of a submission or its last one) also signals the next value of part_sem: what is
// released or idle while a submission is recorded waits for the parts already sent, not for the whole submission
// (vk_mem_note_submit, vk_mem_defer_idle). With the chunked recording the first part goes early, and tying those to the
// value still being recorded kept them alive through it: ht1 died loading the race, staging out of memory with 852 to
// 5 250 objects waiting for a value no wait could reach.
static VkSemaphore part_sem;
static uint64_t part_val;     // newest part value submitted
// MKW_WB_ORDER (vk_mem_wback.c): a part writing bytes of an earlier submission whose write-back is still to come is
// handed to the queue once that value is done (done advances after its write-backs ran). The replay thread waits, not
// the GPU: a GPU wait on a value the CPU signals later made RADV defer the queue's work and a sparse unmap after it
// failed ("Failed to replace a PRT VA region (-22)", device lost at the title, tdiff1).
static uint64_t wb_waits, wb_skips, wb_ns;   // sub_lock: parts that waited since the last log, waits already
                                             // satisfied, time waited

static void wb_wait(uint64_t fence, int last) {   // sub_lock held, before the queue lock; last: the submission's last part
    uint64_t need = vk_mem_wb_need_take(fence, last);
    if (!need) return;
    if (need <= vk_sync_game_done()) {   // (the write-backs are the game's side effects)
        wb_skips++;
        return;
    }
    uint64_t t0 = kern_now_ns();
    // Submitted already (values reach the queue in order); the cap is against a lock the completion thread's write-backs
    // would need being held here.
    if (!vk_sync_game_wait(need, 500000000ull))
        rt_log("vk: MKW_WB_ORDER: the write-back of %llu did not come in 500 ms; part of %llu sent without it",
               (unsigned long long)need, (unsigned long long)fence);
    wb_ns += kern_now_ns() - t0;
    wb_waits++;
}

// Shared with the completion thread (st_lock).
static PlatMutex st_lock = PLAT_MUTEX_INIT;
static PlatCond cv_work = PLAT_COND_INIT;   // a submission, a callback or stop
static PlatCond cv_done = PLAT_COND_INIT;   // done advanced
static uint64_t issued, done;     // newest submitted value; newest value whose side effects ran
static uint64_t issued_part;      // the part value of issued's last part (MKW_GPU_GUARD)
static uint64_t queued;           // newest value with a part on the GPU queue (MKW_EARLY_READ: what may be running)
static uint64_t reserved;         // asynchronous replay: newest value handed out before its submission (>= issued)
static int stop;
typedef struct { Pending *q; int head, n, cap; } PendQ;
static PendQ queue;               // side effects in the order they were added
// MKW_FENCE_CUT (vk_exec.c vk_exec_fence_cut): the side effects the game sees (its write-backs, events, reports) have a
// queue of their own. A submission cut before the temporal upscaler runs them once the part before the cut is done:
// gdone, what the game's fences wait for, then reaches its value while done, what the present, the image acquire and
// every object's lifetime wait for, follows with the rest of its GPU work. Without a cut both move together.
static PendQ gqueue;
static uint64_t gdone;            // newest value whose game side effects ran (>= done)
#define CUTS 8
static struct { uint64_t fence, part, at; } cuts[CUTS];   // the part value the cut of fence waits for; when it was issued
// MKW_WAKE_AHEAD (default 0; "ab"): the game's thread waiting for a value wakes when the GPU has reached it, not when its
// side effects have run after that, and spins for those (up to NEAR_NS): its own wake-up then costs the frame nothing.
// Off: no gain found, though a small one would not have shown (frame +0.04 ms +-0.66; A/B in blocks of 2 s, 60 s of a 24-kart
// Grand Prix at 240 fps asked, 30/12/2026, chain-u1).
#define NEAR_NS 2000000ull
static uint64_t gnear;            // newest value whose game side effects run now, or ran
static int wake_ahead;
static uint64_t gempty[CUTS];     // submissions of the game with nothing in them: done for it with the one before
static uint64_t cut_part;         // sub_lock: the submission being recorded was cut after this part; 0 not, or called off
static int cut_split;             // sub_lock: the split being made is the cut
static _Thread_local int from_game;   // vk_sync_game_submit: the submission is one of the game's, not a present's

// MKW_SUBMIT_THREAD (default 1; "ab" in the B blocks only): a part's vkQueueSubmit2 (vk_sync_split_with) is not made
// on the replay thread, the race frame's critical path, but by the thread "vk submit": in the race ~1,700 parts every
// 1,200 submissions spent ~40 ms a second there, a quarter of the replay thread's time in the kernel (kfp1, kfp2). The
// part takes its place in queue order on the replay thread (sparse order, under the queue lock) and waits in parts[];
// whoever takes the queue lock next submits the waiting parts first (vk_queue_lock), so every other queue operation
// (upload batches, sparse binds, the present, the submission's last part) still comes after them.
typedef struct {
    // The prologue, the part's own buffer, VK_SPLIT_EXTRA chunk buffers and the timestamp tail: vk_sync_split_with's
    // count is (pro ? 2 : 1) + nextra + (tail ? 1 : 0), one more than 2 + VK_SPLIT_EXTRA with both. One short, the
    // memcpy below wrote past the array and the tail buffer was read out of the wait/signal fields (sparse images add
    // that wait; without them the overflow happened to hold the tail itself).
    VkCommandBufferSubmitInfo cbi[3 + VK_SPLIT_EXTRA];
    VkSemaphoreSubmitInfo wait, sig[2];
    VkSubmitInfo2 si;
    uint64_t fence, at;   // at: when it was deferred (kern_now_ns), for the wait the perf line gives
} PendPart;
#define PEND_CAP 32
static PendPart parts[PEND_CAP];   // queue lock
static int pend_head, pend_n;      // queue lock; pend_n also read without it (atomic)
static PlatMutex pend_mx = PLAT_MUTEX_INIT;
static PlatCond pend_cv = PLAT_COND_INIT;
static PlatThread *submit_thread;
static int submit_on = -1;
static _Thread_local int in_flush, is_submitter;
static uint64_t pend_by_thread, pend_by_other, pend_ns, pend_wait_ns;   // queue lock: parts sent by each, time in
                                                                         // vkQueueSubmit2, from deferral to it

// What the submission side is doing, for the line a fence wait that reaches its limit logs (stall_log, #138): since
// when a vkQueueSubmit2 has been running, and the completion thread waiting for the GPU or running a callback (which
// fn); 0 when not.
static int64_t qsub_since, comp_gpu_since, comp_cb_since;
static void (*comp_cb_fn)(void *);

static VkResult queue_submit(VkQueue q, const VkSubmitInfo2 *si) {
    __atomic_store_n(&qsub_since, (int64_t)kern_now_ns(), __ATOMIC_RELAXED);
    vk_pstate_activity();
    VkSubmitInfo2 bare;
    if (vk_sim_on()) bare = *si, bare.commandBufferInfoCount = 0, si = &bare;   // MKW_GPU_SIM: only the semaphores
    VkResult r;
    int ms = 0;
    do r = vkQueueSubmit2(q, 1, si, VK_NULL_HANDLE);
    while (vk_submit_again(r, &ms));
    __atomic_store_n(&qsub_since, 0, __ATOMIC_RELAXED);
    return r;
}

static void part_sent(uint64_t fence, VkResult r) {   // queue lock held
    vk_tl_queue_submit(fence);
    __atomic_store_n(&queued, fence, __ATOMIC_RELEASE);
    if (vk_lost(r)) vk_exec_recent_log();
    if (r != VK_SUCCESS) rt_fatal("vk: vkQueueSubmit2 of a part of value %llu failed (%d)", (unsigned long long)fence, (int)r);
}

// vk_queue_lock, right after taking it: the waiting parts go to the queue, in order, before what the caller submits.
void vk_sync_parts_flush(void) {
    if (!__atomic_load_n(&pend_n, __ATOMIC_ACQUIRE) || in_flush) return;
    in_flush = 1;
    VkQueue q = vk_ctx()->gfx_queue;
    while (pend_n) {
        PendPart *p = &parts[pend_head];
        uint64_t t0 = kern_now_ns();
        pend_wait_ns += t0 - p->at;
        VkResult r = queue_submit(q, &p->si);
        pend_ns += kern_now_ns() - t0;
        if (is_submitter) pend_by_thread++;
        else pend_by_other++;
        part_sent(p->fence, r);
        pend_head = (pend_head + 1) % PEND_CAP;
        __atomic_store_n(&pend_n, pend_n - 1, __ATOMIC_RELEASE);
    }
    in_flush = 0;
}

static void submit_main(void *arg) {
    (void)arg;
    is_submitter = 1;
    plat_mutex_lock(&pend_mx);
    for (;;) {
        while (!__atomic_load_n(&pend_n, __ATOMIC_ACQUIRE)) plat_cond_wait(&pend_cv, &pend_mx);
        plat_mutex_unlock(&pend_mx);
        vk_frame_thread();
        vk_queue_lock();   // sends them
        vk_queue_unlock();
        plat_mutex_lock(&pend_mx);
    }
}

PlatThread *vk_sync_submit_thread(void) { return __atomic_load_n(&submit_thread, __ATOMIC_ACQUIRE); }
PlatThread *vk_sync_completion_thread(void) { return __atomic_load_n(&completion_thread, __ATOMIC_ACQUIRE); }

// Queue lock held, the part's order taken: parts[] gets it, or the queue now when it is full.
static void part_defer(const VkSubmitInfo2 *si, const VkCommandBufferSubmitInfo *cbi, int ncbi,
                       const VkSemaphoreSubmitInfo *sig, uint64_t fence) {
    if (!submit_thread) {
        PlatThread *t = plat_thread_new(submit_main, NULL, "vk submit");
        if (!t) rt_fatal("vk: cannot start the submit thread");
        __atomic_store_n(&submit_thread, t, __ATOMIC_RELEASE);
    }
    if (pend_n == PEND_CAP) vk_sync_parts_flush();
    PendPart *p = &parts[(pend_head + pend_n) % PEND_CAP];
    memcpy(p->cbi, cbi, sizeof *cbi * (size_t)ncbi);
    p->si = *si;
    p->si.pCommandBufferInfos = p->cbi;
    if (si->waitSemaphoreInfoCount) p->wait = *si->pWaitSemaphoreInfos, p->si.pWaitSemaphoreInfos = &p->wait;
    memcpy(p->sig, sig, sizeof *sig * si->signalSemaphoreInfoCount);
    p->si.pSignalSemaphoreInfos = p->sig;
    p->fence = fence;
    p->at = kern_now_ns();
    __atomic_store_n(&pend_n, pend_n + 1, __ATOMIC_RELEASE);
    plat_mutex_lock(&pend_mx);
    plat_cond_signal(&pend_cv);
    plat_mutex_unlock(&pend_mx);
}

// Weak stand-in for vk_exec.c's replay: only empty recordings ({OP_BEGIN, OP_END}) can be submitted.
WEAK int vk_exec_record(VkCommandBuffer cb, const uint64_t *handles, int n, uint64_t fence) {
    (void)cb, (void)fence;
    for (int i = 0; i < n; i++) {
        const op_hdr *h = handles[i] ? nvn_op_first(handles[i]) : NULL;
        if (!h || h->op != OP_BEGIN || h->size < sizeof *h || nvn_op_next(h)->op != OP_END)
            rt_fatal("vk: op replay is not linked");
    }
    return 0;
}

// MKW_TRACE_TL: the completion thread's side effects by callback, run between a value being reached and its waiters
// being released (tl-se1: 1.5 ms a frame on the race frame's critical path). Every 3000 values, the costliest.
static struct { void (*fn)(void *); uint64_t ns, n; } cb_cost[32];
static uint64_t cb_values;

static void cb_note(void (*fn)(void *), uint64_t ns) {   // st_lock not held; completion thread only
    int i = 0;
    while (i < 32 && cb_cost[i].fn && cb_cost[i].fn != fn) i++;
    if (i == 32) return;
    cb_cost[i].fn = fn, cb_cost[i].ns += ns, cb_cost[i].n++;
}

static void cb_log(uint64_t values) {
    cb_values += values;
    if (cb_values < 3000) return;
    char buf[1200];
    int k = 0;
    for (int i = 0; i < 32 && cb_cost[i].fn && k < (int)sizeof buf - 80; i++)
        k += snprintf(buf + k, sizeof buf - (size_t)k, "; build/mkw+%#llx %.3f ms (%llu)",
                      (unsigned long long)((uintptr_t)cb_cost[i].fn - plat_exe_base()),
                      cb_cost[i].ns / 1e6 / (double)cb_values, (unsigned long long)cb_cost[i].n);
    rt_log("vk: completion side effects per value over %llu values (MKW_TRACE_TL, tools/run/sym.py)%s",
           (unsigned long long)cb_values, buf);
    memset(cb_cost, 0, sizeof cb_cost), cb_values = 0;
}

// A slow load can leave the timeline still for seconds; if it finishes, the report below says it was slow. The report
// has to come before the kernel resets the GPU: under amdgpu's lockup_timeout (5 s for gfx on the Steam Deck, SteamOS's
// amdgpu.lockup_timeout=5000,...) a 5 s report lost that race and mkw ended without a line (three hangs on
// 13-14/11/2026, "ring gfx_0.0.0 timeout ... Process mkw"). So on amdgpu it comes after two fifths of the gfx
// timeout (2 s on the Deck, at least 1 s), and elsewhere after 5 s as #297 validated it for NVIDIA (Xid 109).
// An unavailable, empty or zero parameter leaves the kernel default unknown: current upstream uses 2 s, older kernels
// used 10 s (docs.kernel.org/gpu/amdgpu/module-parameters.html and docs.kernel.org/5.16/gpu/amdgpu.html). Use 1 s then
// so the report precedes the shortest documented default, even though slow loads may produce more reports.
// MKW_GPU_HANG_MS sets it (0: no report).
static uint64_t hang_ns(const VkCtx *c) {
    const char *e = cfg_get("MKW_GPU_HANG_MS");
    if (e && *e) return strtoull(e, NULL, 10) * 1000000ull;
    uint64_t ms = 5000;
#if defined(__linux__)
    if (c->props.vendorID == 0x1002) {
        FILE *f = fopen("/sys/module/amdgpu/parameters/lockup_timeout", "r");
        long t = 0;   // the gfx timeout in ms is the first of the list; a negative value means no kernel timeout
        int read = f ? fscanf(f, "%ld", &t) : 0;
        if (read != 1 || t == 0) {
            ms = 1000;
            rt_log("vk: hang report after %llu ms (amdgpu lockup_timeout unavailable or default)",
                   (unsigned long long)ms);
        } else if (t > 0 && (uint64_t)t * 2 / 5 < ms) {
            ms = (uint64_t)t * 2 / 5 < 1000 ? 1000 : (uint64_t)t * 2 / 5;
            rt_log("vk: hang report after %llu ms (amdgpu lockup_timeout %ld ms)", (unsigned long long)ms, t);
        }
        if (f) fclose(f);
    }
#else
    (void)c;
#endif
    return ms * 1000000ull;
}

// MKW_FENCE_CUT: how long the last cut submission's rest took on the GPU after its cut, for the timestamp reports, which
// carry the submission's GPU end to the game (vk_exec_xfer.c counter_cb): it picks its present interval by it, and must
// see the upscaler's time too.
static uint64_t cut_at, cut_rest_ns;   // completion thread
static int cut_running;
uint64_t vk_sync_cut_rest_ns(void) {
    if (!cut_running || !cut_rest_ns) return 0;
    uint64_t elapsed = kern_now_ns() - cut_at;   // earlier callbacks already spent this much of the tail
    return cut_rest_ns > elapsed ? cut_rest_ns - elapsed : 0;
}

// A tail already over when the callbacks end has no usable timing sample: it may have ended at any point during them.
// In particular, do not teach the next frame that a slow write-back was time spent on the GPU.
static void cut_finished(int had_tail) {
    cut_rest_ns = had_tail ? kern_now_ns() - cut_at : 0;
    cut_at = 0;
}

static int due(const PendQ *q, uint64_t reached) { return q->n && q->q[q->head].fence <= reached; }

// MKW_WB_JOIN (default 1; 0; "ab"): a submission recorded in chunks has a list of written ranges for each thread that recorded
// it, and their write-backs ran one list after the other, each until its slowest range was done: 4 to 5 jobs of ~0.23 ms a frame
// of a 24-kart Grand Prix, with the game waiting (chain-u1, 30/12/2026). Now they are one job (vk_exec_cb.c). A list is only
// ever run earlier than it stood, and not past an entry that writes the game's memory itself (a uniform update after the cut).
// With MKW_MMERGE_MAP, both against neither, from the cut to the game going on: 1.09 -> 0.79 ms on Moo Moo Meadows, 1.16 -> 0.68
// on Rainbow Road; the frame -0.23 ms +-0.18 and -0.13 +-0.10, its p95 8.70 -> 8.01 and 7.83 -> 7.38. This one's share of the
// stretch: 0.14 and 0.28 ms, +-0.03 (A/B in blocks of 0.5 s, 66 s at 240 fps asked; chain-join2, chain-rain3, 30/12/2026).
#define JOIN_MAX 32
static int gather(PendQ *q, const Pending *first, void **arg) {   // st_lock held; q->head: the entry after first
    int n = 0;
    arg[n++] = first->arg;
    for (int i = q->head; i < q->head + q->n && n < JOIN_MAX && q->q[i].fence == first->fence; i++) {
        if (q->q[i].fn && q->q[i].kind == VK_DUE_WB) arg[n++] = q->q[i].arg, q->q[i].fn = NULL;
        else if (q->q[i].fn && q->q[i].kind != VK_DUE_PASS) break;
    }
    return n;
}

static void run_due(PendQ *q, uint64_t reached) {   // st_lock held, left for each callback; completion thread
    static int join = -1;
    if (join < 0) join = rt_knob("WB_JOIN", "1");
    while (due(q, reached)) {
        Pending p = q->q[q->head++];
        q->n--;
        if (!p.fn) continue;   // gathered
        void *all[JOIN_MAX];
        int n = p.kind == VK_DUE_WB && RT_KNOB_ON(join) ? gather(q, &p, all) : 1;
        plat_mutex_unlock(&st_lock);
        __atomic_store_n(&comp_cb_fn, p.fn, __ATOMIC_RELAXED);
        __atomic_store_n(&comp_cb_since, (int64_t)kern_now_ns(), __ATOMIC_RELAXED);
        if (vk_tl_on() > 0) {
            uint64_t t0 = kern_now_ns();
            if (n > 1) vk_exec_written_all(all, n);
            else p.fn(p.arg);
            cb_note(p.fn, kern_now_ns() - t0);
        } else if (n > 1) {
            vk_exec_written_all(all, n);
        } else {
            p.fn(p.arg);
        }
        __atomic_store_n(&comp_cb_since, 0, __ATOMIC_RELAXED);
        plat_mutex_lock(&st_lock);
    }
}

static uint64_t with_empty(uint64_t v);
// st_lock held: the game's side effects up to value ran. Only a cut can release empty follow-ups ahead of the GPU.
static void game_reached(uint64_t value) {
    uint64_t was = gdone, v = value > gdone ? value : gdone;
    if (v > done) {
        uint64_t first = v;
        v = with_empty(v);
        if (v > first) vk_tl_reached(first, v, 0);
    }
    if (v == was) return;
    __atomic_store_n(&gdone, v, __ATOMIC_RELEASE);
    plat_cond_broadcast(&cv_done);
    vk_tl_reached(was, v, 1);
}

static uint64_t with_empty(uint64_t v) {   // st_lock held: v and the empty submissions right after it
    while (v < issued && gempty[(v + 1) % CUTS] == v + 1) v++;
    return v;
}

static void game_near(uint64_t value) {   // st_lock held: the GPU's part of value is done, its side effects run now
    if (!RT_KNOB_ON(wake_ahead) || value <= gnear) return;
    gnear = with_empty(value);
    plat_cond_broadcast(&cv_done);
}

static int part_wait_ns(uint64_t value, uint64_t timeout_ns);

// The completion thread's wait for a cut's part, issued at `at`. MKW_GPU_POLL (default 0; "ab"): asleep until a little
// before the time the last cuts took, then the semaphore is polled (up to POLL_NS more): a thread the GPU's interrupt
// has to wake runs some 50-100 us after the work ended. Off: no gain found, though one
// under ~0.4 ms would not have shown (frame -0.07 ms +-0.38, chain-u1 as above).
#define POLL_NS 1000000ull
static int gpu_poll;
static int cut_wait_ns(uint64_t part, uint64_t at, uint64_t timeout_ns) {
    static uint64_t took;   // smoothed, from the issue to the cut's end
    uint64_t now = kern_now_ns();
    if (RT_KNOB_ON(gpu_poll) && at && took) {
        uint64_t from = at + took - took / 4;
        if (from > now && part_wait_ns(part, from - now)) return took -= took / 16, 1;   // sooner than thought
        for (uint64_t t0 = kern_now_ns(), v; (now = kern_now_ns()) - t0 < POLL_NS;) {
            if (vkGetSemaphoreCounterValue(vk_ctx()->device, part_sem, &v) == VK_SUCCESS && v >= part) {
                took = (took * 7 + (now - at)) / 8;
                return 1;
            }
            for (int i = 0; i < 32; i++) plat_pause();
        }
    }
    int ok = part_wait_ns(part, timeout_ns);
    now = kern_now_ns();
    if (ok && at && now - at < 20000000ull) took = took ? (took * 7 + (now - at)) / 8 : now - at;
    return ok;
}

// MKW_RELEASE_FIRST (default 0; "ab"): the game's waits for a value end before the completion thread frees what its
// commands used (descriptor pools, buffers, views), which the game does not see. 0: after that, as before.
// Off: no gain found, though a small one would not have shown (frame +0.06 ms +-0.46; blocks of 2 s, 64 s, 30/12/2026, chain-m1).
static int release_first;

// When the completion thread saw each of the last values done: the present thread reads there how long before its slot a
// frame was ready, instead of looking at the timeline twice a millisecond while it waits for the slot.
#define DONE_AT_N 64
static uint64_t done_at[DONE_AT_N];

static void done_note(uint64_t was, uint64_t reached) {   // before done moves
    uint64_t t = kern_now_ns();
    for (uint64_t v = reached - was > DONE_AT_N ? reached - DONE_AT_N : was; v < reached;)
        v++, __atomic_store_n(&done_at[v % DONE_AT_N], t, __ATOMIC_RELAXED);
}

uint64_t vk_sync_done_at(uint64_t value) {
    uint64_t d = vk_sync_fence_done();
    if (value > d) return 0;
    if (d - value >= DONE_AT_N) value = d - DONE_AT_N + 1;   // its own moment is written over: a later one's
    return __atomic_load_n(&done_at[value % DONE_AT_N], __ATOMIC_RELAXED);
}

static void completion_main(void *arg) {
    VkCtx *c = arg;
    const uint64_t hang = hang_ns(c);
    release_first = rt_knob("RELEASE_FIRST", "0");
    wake_ahead = rt_knob("WAKE_AHEAD", "0"), gpu_poll = rt_knob("GPU_POLL", "0");
    plat_mutex_lock(&st_lock);
    for (;;) {
        while (!stop && done == issued && !due(&queue, done) && !due(&gqueue, gdone))
            plat_cond_wait(&cv_work, &st_lock);
        if (stop) break;
        uint64_t reached = done;
        if (issued > done) {
            uint64_t want = done + 1;
            if (cuts[want % CUTS].fence == want && gdone < want) {   // MKW_FENCE_CUT: the game's part of it first
                uint64_t part = cuts[want % CUTS].part, at = cuts[want % CUTS].at;
                plat_mutex_unlock(&st_lock);
                int ok = cut_wait_ns(part, at, 100000000ull);
                plat_mutex_lock(&st_lock);
                if (ok) {
                    simtrace("cr", want, 0, 0);   // MKW_SIMTRACE: the GPU reached the cut of want
                    game_near(want);
                    vk_tl_reached(want - 1, want, 0);
                    cut_at = kern_now_ns();
                    cut_running = 1;
                    run_due(&gqueue, want);
                    cut_running = 0;
                    game_reached(want);
                    simtrace("cg", want, 0, 0);   // MKW_SIMTRACE: and the game goes on
                    plat_mutex_unlock(&st_lock);
                    mem_early_part_wake();
                    plat_mutex_lock(&st_lock);
                } else {
                    cuts[want % CUTS].fence = 0;   // a stuck GPU: the wait below reports it
                }
                continue;
            }
            plat_mutex_unlock(&st_lock);
            vk_frame_thread();
            uint64_t seen;   // discard this timing sample if the GPU finished during run_due; still wait for host visibility
            if (cut_at && vkGetSemaphoreCounterValue(c->device, c->timeline, &seen) == VK_SUCCESS && seen >= want)
                cut_finished(0);
            VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1,
                                      .pSemaphores = &c->timeline, .pValues = &want};
            __atomic_store_n(&comp_gpu_since, (int64_t)kern_now_ns(), __ATOMIC_RELAXED);
            VkResult r = vkWaitSemaphores(c->device, &wi, 100000000ull);   // 100 ms: stop is checked between waits
            __atomic_store_n(&comp_gpu_since, 0, __ATOMIC_RELAXED);
            if (vk_lost(r)) vk_exec_recent_log();
            if (r != VK_SUCCESS && r != VK_TIMEOUT) rt_fatal("vk: vkWaitSemaphores failed (%d; device lost?)", (int)r);
            vkGetSemaphoreCounterValue(c->device, c->timeline, &reached);
            if (vk_sim_on()) {   // MKW_GPU_SIM: done follows the simulated GPU's clock, behind the real timeline
                plat_mutex_lock(&st_lock);
                uint64_t d = done, top = reached < issued ? reached : issued;
                plat_mutex_unlock(&st_lock);
                reached = vk_sim_reached(d, top);
            }
            // A hang the driver never reports as a lost device (NVIDIA 620.70.06 on Linux, Xid 109 "CTX SWITCH
            // TIMEOUT", six times on 13/11/2026: this wait timed out for ever and the log named nothing; #13, #206):
            // after `hang` without the timeline moving, the breadcrumbs say what the GPU had started and not finished.
            // Once per stuck episode: a false report during a long load does not use up a later real one.
            static uint64_t stuck_since;   // this thread only
            static int hang_logged;
            static uint64_t slow_of, slow_after;   // a reported submission that ended, and the newest issued then
            uint64_t ended = 0;
            if (reached >= want) {
                // A long submission, not a hang, in 4 of 22 Deck runs (0.1.11, 2 s), all in loads. But this wait also
                // ends when the kernel kills the job: amdgpu signals its fence at lockup_timeout (#860: 1.9 s under the
                // 2 s default, 10.3 s under 10 s; #901: 14.6 s) and the lost device shows at the next submit. So the
                // verdict waits for a submission made after this one ended to finish.
                if (hang_logged) {
                    rt_log("vk: the GPU's wait for submission %llu ended after %.1f s: slow, or the kernel reset the GPU",
                           (unsigned long long)want, (kern_now_ns() - stuck_since) / 1e9);
                    ended = want;
                }
                stuck_since = 0, hang_logged = 0;
            } else if (!stuck_since) stuck_since = kern_now_ns();
            else if (hang && !hang_logged && kern_now_ns() - stuck_since >= hang) {
                rt_log("vk: the GPU has not finished submission %llu in %.1f s and the driver reports no device loss",
                       (unsigned long long)want, hang / 1e9);
                vk_crumbs_report_hang();
                hang_logged = 1;
            }
            if (cut_at && reached >= want) cut_finished(1);
            plat_mutex_lock(&st_lock);
            if (reached > issued) reached = issued;
            if (reached > gdone) vk_tl_reached(gdone, reached, 0);
            if (ended) slow_of = ended, slow_after = issued;
            else if (slow_of && reached > slow_after) {   // lastrun.py reads "it was slow, not hung"
                rt_log("vk: the GPU finished submission %llu after submission %llu: it was slow, not hung",
                       (unsigned long long)reached, (unsigned long long)slow_of);
                slow_of = 0;
            }
        }
        if (reached > done) game_near(reached);
        run_due(&gqueue, reached > gdone ? reached : gdone);
        if (reached > done && RT_KNOB_ON(release_first)) game_reached(reached);
        run_due(&queue, reached);
        if (reached > done) {
            // Waiters are released first: freeing what the completed work used is not a side effect the guest sees,
            // and the game's main thread waits on these fences (nvnSyncWait 40% of it in the cup movie, live33).
            uint64_t was = done;
            done_note(was, reached);
            __atomic_store_n(&done, reached, __ATOMIC_RELEASE);
            game_reached(reached);
            plat_cond_broadcast(&cv_done);
            plat_mutex_unlock(&st_lock);
            mem_early_part_wake();
            if (vk_tl_on() > 0) cb_log(reached - was);
            vk_mem_collect_try();
            plat_mutex_lock(&st_lock);
        }
    }
    plat_mutex_unlock(&st_lock);
    return;
}

void vk_sync_start(void) {
    if (__atomic_load_n(&started, __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&start_lock);
    if (!started) {
        if (!vk_init()) rt_fatal("vk: %s", gfx_window_failed() ? gfx_window_failed() : "no usable Vulkan device (see the vk: lines above; MKW_GPU=null runs without a GPU)");
        VkCtx *c = vk_ctx();
        VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                      .queueFamilyIndex = c->gfx_family};
        if (vkCreateCommandPool(c->device, &pi, NULL, &cmd_pool) != VK_SUCCESS) rt_fatal("vk: submission command pool");
        vk_ts_start(c);
        uint64_t now = 0;
        vkGetSemaphoreCounterValue(c->device, c->timeline, &now);
        if (issued > now) {   // a new device after vk_shutdown: values keep increasing for the front end
            VkSemaphoreSignalInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .semaphore = c->timeline,
                                        .value = issued};
            if (vkSignalSemaphore(c->device, &si) != VK_SUCCESS) rt_fatal("vk: timeline restart at %llu", (unsigned long long)issued);
            now = issued;
        }
        plat_mutex_lock(&st_lock);
        issued = done = gdone = now;
        cut_at = cut_rest_ns = 0;
        if (reserved < now) reserved = now;
        stop = 0;
        plat_mutex_unlock(&st_lock);
        if (!part_sem) {
            VkSemaphoreTypeCreateInfo ti = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                                            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = part_val};
            VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &ti};
            if (vkCreateSemaphore(c->device, &si, NULL, &part_sem) != VK_SUCCESS) rt_fatal("vk: part semaphore");
        }
        vk_mem_note_submit(part_val);
        completion_thread = plat_thread_new(completion_main, c, "vk completion");
        if (!completion_thread) rt_fatal("vk: cannot start the completion thread");
        __atomic_store_n(&started, 1, __ATOMIC_RELEASE);
        vk_astc_mode();   // decides MKW_ASTC and builds the ASTC decoder now, not at the first ASTC upload
    }
    plat_mutex_unlock(&start_lock);
}

// The index of a command buffer the GPU no longer uses, claimed for value `fence`. Called with sub_lock held; may move
// slots[].
static int claim_slot(VkCtx *c, uint64_t fence) {
    uint64_t gpu = 0;
    vkGetSemaphoreCounterValue(c->device, c->timeline, &gpu);
    for (int i = 0; i < nslots; i++)
        if (slots[i].fence <= gpu) {
            slots[i].fence = fence;
            return i;
        }
    CmdSlot *n = realloc(slots, sizeof *n * (size_t)(nslots + 1));
    if (!n) rt_fatal("vk: out of memory (command buffers)");
    slots = n;
    CmdSlot *s = &slots[nslots];
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cmd_pool,
                                      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    if (vkAllocateCommandBuffers(c->device, &ai, &s->cb) != VK_SUCCESS) rt_fatal("vk: command buffer allocation");
    s->fence = fence;
    return nslots++;
}

int vk_sync_cb_count(void) { return nslots; }   // command buffers made for submissions, never freed (vk_mem_log.c)

static CmdSlot *take_slot(VkCtx *c, uint64_t fence) {
    cur_slot = claim_slot(c, fence);
    return &slots[cur_slot];
}

// The copies the replay's first accesses to VRAM mirrors queued (vk_memory.c), in a command buffer of their own that is
// submitted right before the part that needs them and timed like a part; VK_NULL_HANDLE when there are none. After the
// part was recorded, sub_lock held; may move slots[].
// First brings the shadow storage up to date with the CPU's writes, which needs no command buffer.
static uint64_t fe_waits, fe_ns;   // sub_lock: MKW_FENCE_EARLY's waits before a shadow copy, since the last log

static VkCommandBuffer prologue(VkCtx *c, uint64_t fence, int last) {
    // The write-back this part must wait for comes before its merge bases (vk_mem_shadow_sync), which are the shadow's
    // bytes as the part finds them: taken while the earlier writer still ran (only with the game ahead of the GPU), they
    // lacked its bytes, and this submission's write-back took guest memory, which had them by then, for the CPU's and
    // left it a frame old.
    if (mem_early_part_on() > 0) wb_wait(fence, last);
    // MKW_FENCE_EARLY: the game was told a fence was done once recorded and may now rewrite what that GPU work still
    // reads; the copy into shadow storage that would carry those writes waits for it. As wb_wait, under sub_lock: the
    // completion thread does not take it.
    // MKW_FENCE_EARLY_GUARD: 1 this wait before every part (fe1: 7.7 ms each, ~0.6 a frame); 0 none (a measurement:
    // fe3 found 20 copies over bytes a running submission read); unset or 2 the precise one, only the copies that change
    // such bytes wait (vk_mem_race.c race_wait), which also covers the shadow thread's copies.
    static int guard = -1;
    if (guard < 0) guard = cfg_get("MKW_FENCE_EARLY_GUARD") ? atoi(cfg_get("MKW_FENCE_EARLY_GUARD")) : 2;
    uint64_t rel = __atomic_load_n(&mem_early_rel, __ATOMIC_ACQUIRE);
    if (mem_fence_early && guard == 1 && rel > vk_sync_fence_done()) {
        uint64_t t0 = kern_now_ns();
        vk_sync_fence_wait(rel, 2000000000ull);
        fe_waits++, fe_ns += kern_now_ns() - t0;
    }
    vk_mem_shadow_sync(fence, last);   // shadow storage: the CPU's writes go in before the part is submitted
    if (!vk_mem_mirror_pending()) return VK_NULL_HANDLE;
    int i = claim_slot(c, fence);   // before reading slots: the claim may move it
    VkCommandBuffer cb = slots[i].cb;
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    if (vk_guard_on()) vk_guard_cb_begin(cb);
    int pair = vk_ts_open(cb);
    vk_mem_mirror_prologue(cb);
    vk_ts_close(cb, pair, fence);
    vkEndCommandBuffer(cb);
    return cb;
}

// MKW_TRACE=perf: where a submission's time goes, summed per log line (every 1200 submissions): waiting for sub_lock
// (another thread's submission), the walk and recording, the uploads, the shadow sync and the queue submit.
// The split's last stretch is told apart: vkQueueSubmit2 itself, claiming the next buffer and beginning it.
enum { SS_LOCK, SS_RECORD, SS_RECORD_CPU, SS_WALK, SS_UPLOAD, SS_PROLOGUE, SS_QUEUE, SS_SPLIT_END, SS_SPLIT_PRO, SS_SPLIT_Q,
       SS_SPLIT_SUBMIT2, SS_SPLIT_CLAIM, SS_SPLIT_BEGIN, SS_N };

// The recording's CPU time on its thread: against its wall time, how long the thread was off the CPU meanwhile.
static uint64_t thread_cpu_ns(void) { return plat_self_cpu_ns(); }
static uint64_t ss_ns[SS_N], ss_subs, ss_t0;   // sub_lock, except ss_ns[SS_LOCK]'s add (atomic)
static uint64_t ss_splits;                      // sub_lock: parts submitted since the last line

static void ss_log(void) {
    static const char *const name[SS_N] = {"waiting for another thread's submission", "recording", "of it on the CPU",
                                           "of it in vk_exec_record", "uploads", "shadow sync and prologue", "queue submit",
                                           "splits: recorder drain and end", "splits: uploads, shadow sync, prologue",
                                           "splits: queue submit and next buffer", "of it vkQueueSubmit2",
                                           "of it claiming the next buffer", "of it beginning it"};
    uint64_t now = kern_now_ns(), span = ss_t0 ? now - ss_t0 : 0;
    ss_t0 = now;
    if (span) {
        char buf[1024];
        int k = 0;
        for (int i = 0; i < SS_N; i++)
            k += snprintf(buf + k, sizeof buf - (size_t)k, "%s%s %.1f", i ? ", " : "", name[i],
                          __atomic_load_n(&ss_ns[i], __ATOMIC_RELAXED) * 1e3 / (double)span);
        rt_log("perf: submit time in ms per s of wall clock over %llu submissions and %llu parts: %s",
               (unsigned long long)ss_subs, (unsigned long long)ss_splits, buf);
        vk_queue_lock();
        if (pend_by_thread || pend_by_other)
            rt_log("perf: parts sent by the submit thread %llu, by others taking the queue lock %llu, vkQueueSubmit2 "
                   "%.1f ms per s, %.1f us a part from its deferral to it (MKW_SUBMIT_THREAD)",
                   (unsigned long long)pend_by_thread, (unsigned long long)pend_by_other, pend_ns * 1e3 / (double)span,
                   pend_wait_ns / 1e3 / (double)(pend_by_thread + pend_by_other));
        pend_by_thread = pend_by_other = pend_ns = pend_wait_ns = 0;
        vk_queue_unlock();
        if (plat_lock_report(0, buf, sizeof buf)) rt_log("perf: lock waits since the last line (MKW_LOCK_PROF):%s", buf);
        if (plat_lock_report(1, buf, sizeof buf))
            rt_log("perf: lock holds a thread slept on since the last line (MKW_LOCK_PROF):%s", buf);
    }
    for (int i = 0; i < SS_N; i++) __atomic_store_n(&ss_ns[i], 0, __ATOMIC_RELAXED);
    ss_subs = ss_splits = 0;
}

VkCommandBuffer vk_sync_split(void) { return vk_sync_split_with(NULL, 0); }

// The part sent now ends what the game waits for of the submission; called off when the rest turns out to write
// something else the game may read (vk_sync_cut_cancel).
VkCommandBuffer vk_sync_cut(void) {
    cut_split = 1;
    VkCommandBuffer cb = vk_sync_split_with(NULL, 0);
    cut_split = 0;
    cut_part = part_val;
    return cb;
}

void vk_sync_cut_cancel(void) { cut_part = 0, vk_exec_tail = 0; }

// MKW_EARLY_PART (core/memory/memory_early_sub.c): the ops of its submission the next part's commands hold, set by its
// caller (vk_exec.c maybe_split, vk_exec_par.c send_ready); the pages early reads wait for that are final there get
// their write-back in a command buffer of the part (early_part) and the part's value once it is submitted.
static uint64_t split_cover;   // sub_lock
void vk_sync_split_cover(uint64_t ops) { split_cover = ops; }

static int part_wait_ns(uint64_t value, uint64_t timeout_ns) {
    VkCtx *c = vk_ctx();
    if (!c || !part_sem) return 0;
    VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1,
                              .pSemaphores = &part_sem, .pValues = &value};
    return vkWaitSemaphores(c->device, &wi, timeout_ns) == VK_SUCCESS;
}

static int gpu_wait_ns(uint64_t fence, uint64_t timeout_ns) {   // the timeline itself, not the completion thread's done
    VkCtx *c = vk_ctx();
    if (!c) return 0;
    VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1,
                              .pSemaphores = &c->timeline, .pValues = &fence};
    return vkWaitSemaphores(c->device, &wi, timeout_ns) == VK_SUCCESS;
}

#define EARLY_MAX 32
// The final pages in pages, their write-back in *cb (a claimed slot) when there is any; their number.
static int early_part(VkCtx *c, VkCommandBuffer *cb, uint64_t *pages) {
    uint64_t ops = split_cover;
    split_cover = 0;
    *cb = VK_NULL_HANDLE;
    int on = mem_early_part_on();
    if (!ops || on <= 0 || !RT_KNOB_ON(on)) return 0;   // "ab": the A blocks' parts publish nothing
    static int set;
    if (!set) set = 1, mem_early_set_part(part_wait_ns, gpu_wait_ns, vk_mem_shadow_on() ? vk_mem_wb_page : NULL);   // before the first value is published
    int n = mem_early_part_pages(pages, EARLY_MAX, cur_fence), k = 0;
    for (int i = 0; i < n; i++)   // the cheap test first: most parts hold no candidate's last write
        if (vk_exec_early_final(cur_fence, pages[i], pages[i] + 0x1000, ops)) pages[k++] = pages[i];
    if (!(n = k)) return 0;
    int ei = claim_slot(c, cur_fence);
    *cb = slots[ei].cb;
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(*cb, &bi);
    if (vk_guard_on()) vk_guard_cb_begin(*cb);
    int cand = n;
    n = vk_mem_mirror_early(*cb, pages, n, cur_fence, ops);
    vkEndCommandBuffer(*cb);
    static uint64_t wp = 1;   // MKW_TRACE_WPAGE (diagnosis): that page's publications, the first 64 (in MKW_PROBE's window)
    static int nwp;
    if (wp == 1) wp = cfg_get("MKW_TRACE_WPAGE") ? strtoull(cfg_get("MKW_TRACE_WPAGE"), NULL, 16) & ~0xfffull : 0;
    uint64_t wpl = wp && (!cfg_get("MKW_PROBE") || seqwatch_probe()) ? wp : 0;   // outside the window: nothing logged
    for (int i = 0; wpl && i < n; i++)
        if (pages[i] == wpl && nwp++ < 64)
            rt_log("vk: early part of fence %llu covers %llu ops, part %llu: page %#llx final (%d candidates final by "
                   "the walk)", (unsigned long long)cur_fence, (unsigned long long)ops, (unsigned long long)(part_val + 1),
                   (unsigned long long)pages[i], cand);
    // MKW_TRACE=perf with MKW_AB: parts that published, and the ops they covered, per block kind (MKW_EARLY_WALK ab:
    // the early walk should publish at chunk 0's part, ~3 000 ops, against the last, ~36 000)
    static uint64_t pubs[2], pub_ops[2];
    if (n && (rt_trace & RT_TRACE_PERF)) {
        int b = rt_ab() != 0;
        pubs[b]++, pub_ops[b] += ops;
        if (pubs[0] + pubs[1] >= 600) {
            rt_log("perf: early part publications over 600: A %llu at %.0f ops, B %llu at %.0f ops (MKW_EARLY_PART)",
                   (unsigned long long)pubs[0], pubs[0] ? (double)pub_ops[0] / (double)pubs[0] : 0.0,
                   (unsigned long long)pubs[1], pubs[1] ? (double)pub_ops[1] / (double)pubs[1] : 0.0);
            pubs[0] = pubs[1] = pub_ops[0] = pub_ops[1] = 0;
        }
    }
    return n;
}

VkCommandBuffer vk_sync_split_with(const VkCommandBuffer *extra, int nextra) {
    simtrace("sp", cur_fence, (uint64_t)nextra, 0);   // MKW_SIMTRACE: a part of the submit goes (chunks after it)
    VkCtx *c = vk_ctx();
    VkCommandBuffer cb = slots[cur_slot].cb;
    int ss = (rt_trace & RT_TRACE_PERF) != 0;
    uint64_t q0 = ss ? kern_now_ns() : 0, q1;
    rec_end();   // every command of the part is in cb
    simtrace("s0", cur_fence, 0, 0);   // MKW_SIMTRACE: the recorder thread caught up
    // The extra command buffers (MKW_REPLAY_PAR's chunks) come from the pools of the threads that recorded them, and
    // those threads ended them: this thread must not record into them or end them, because their thread may already be
    // recording its next chunk from the same pool, and a VkCommandPool is used by one thread at a time (Vulkan's
    // external synchronization). Doing it here made the validation layer report "THREADING ERROR: VkCommandPool is
    // simultaneously used" in vkCmdWriteTimestamp and vkEndCommandBuffer, and amdvlk64.dll crash (c0000005) after ~3
    // minutes of race (RX 7900 GRE, AMD 26.10.1, 11/11/2026). The part's GPU time still spans the chunks after it: its
    // end timestamp goes into a command buffer of this thread's own pool, submitted after them.
    VkCommandBuffer tail = VK_NULL_HANDLE;
    if (nextra && vk_ts_pending()) {
        int ti = claim_slot(c, cur_fence);   // first, on its own: it may move slots (cb was read before)
        tail = slots[ti].cb;
        VkCommandBufferBeginInfo tbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        vkBeginCommandBuffer(tail, &tbi);
        if (vk_guard_on()) vk_guard_cb_begin(tail);
        vk_ts_end(tail, cur_fence);
        vkEndCommandBuffer(tail);
    } else {
        vk_ts_end(cb, cur_fence);   // with chunks but untimed, this only forgets the part's (unused) pair
    }
    vkEndCommandBuffer(cb);
    if (ss) q1 = kern_now_ns(), ss_ns[SS_SPLIT_END] += q1 - q0, q0 = q1;
    vk_queue_lock();
    vk_sparse_order(cur_fence, 2);   // its sparse binds first: the uploads may copy into the levels they bind
    vk_queue_unlock();
    vk_upload_flush(0);   // the uploads this part asked for precede it in queue order
    simtrace("su", cur_fence, 0, 0);   // MKW_SIMTRACE: uploads flushed
    VkCommandBuffer pro = prologue(c, cur_fence, cut_split);
    simtrace("sq", cur_fence, 0, 0);   // prologue made
    uint64_t epages[EARLY_MAX], cover = split_cover;
    VkCommandBuffer ecb;
    int nep = early_part(c, &ecb, epages);   // after the prologue: it records the bases the early merges read
    if (ss) q1 = kern_now_ns(), ss_ns[SS_SPLIT_PRO] += q1 - q0, q0 = q1;
    VkCommandBufferSubmitInfo cbi[4 + VK_SPLIT_EXTRA] = {
        {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = pro},
        {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb}};
    if (nextra > VK_SPLIT_EXTRA) rt_fatal("vk: %d command buffers after a part (at most %d)", nextra, VK_SPLIT_EXTRA);
    for (int i = 0; i < nextra; i++)
        cbi[2 + i] = (VkCommandBufferSubmitInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = extra[i]};
    int ncb = 2 + nextra;
    if (ecb) cbi[ncb++] = (VkCommandBufferSubmitInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = ecb};
    if (tail) cbi[ncb++] = (VkCommandBufferSubmitInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = tail};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                        .commandBufferInfoCount = (uint32_t)ncb - (pro ? 0u : 1u),
                        .pCommandBufferInfos = pro ? cbi : cbi + 1};
    VkSemaphoreSubmitInfo sig[2] = {{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = part_sem,
                                     .value = part_val + 1, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT}};
    wb_wait(cur_fence, cut_split);
    simtrace("s1", cur_fence, 0, 0);   // MKW_SIMTRACE: past the write-back wait
    vk_queue_lock();
    simtrace("s2", cur_fence, 0, 0);   // holding the queue
    VkSparseOrder so = vk_sparse_order(cur_fence, 1);   // sparse binds made for it, behind every earlier submission
    VkSemaphoreSubmitInfo bw = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = so.wsem, .value = so.wait,
                                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
                          os = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = so.ssem, .value = so.signal,
                                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    if (so.wsem && (so.wait || so.wsem != so.ssem)) si.waitSemaphoreInfoCount = 1, si.pWaitSemaphoreInfos = &bw;
    if (so.ssem) sig[1] = os;
    si.signalSemaphoreInfoCount = so.ssem ? 2 : 1, si.pSignalSemaphoreInfos = sig;
    uint64_t k0 = ss ? kern_now_ns() : 0;
    if (submit_on < 0) submit_on = rt_knob("SUBMIT_THREAD", "1");
    if (RT_KNOB_ON(submit_on)) {
        part_defer(&si, pro ? cbi : cbi + 1, (int)si.commandBufferInfoCount, sig, cur_fence);
    } else {
        VkResult r = queue_submit(c->gfx_queue, &si);
        part_sent(cur_fence, r);
    }
    if (ss) ss_ns[SS_SPLIT_SUBMIT2] += kern_now_ns() - k0, ss_splits++;
    vk_queue_unlock();
    if (mem_early_logging())   // MKW_EARLY_LOG
        rt_log("elog part %llu fence %llu part %llu ops %llu chunks %d prologue %d", (unsigned long long)kern_now_ns(),
               (unsigned long long)cur_fence, (unsigned long long)(part_val + 1), (unsigned long long)cover, nextra, pro != 0);
    if (vk_sim_on()) vk_sim_part();
    for (int i = 0; i < nep; i++) mem_early_part_pub(epages[i], cur_fence, part_val + 1);   // MKW_EARLY_PART
    vk_mem_note_submit(++part_val);   // objects destroyed from here on may be in use by the part just submitted
    if (ss) k0 = kern_now_ns();
    CmdSlot *s = take_slot(c, cur_fence);   // the submitted part keeps its slot until the value is reached
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (ss) q1 = kern_now_ns(), ss_ns[SS_SPLIT_CLAIM] += q1 - k0, k0 = q1;
    vkBeginCommandBuffer(s->cb, &bi);
    if (ss) ss_ns[SS_SPLIT_BEGIN] += kern_now_ns() - k0;
    if (vk_guard_on()) vk_guard_cb_begin(s->cb);
    vk_ts_begin(s->cb);
    rec_begin(s->cb);
    if (ss) ss_ns[SS_SPLIT_Q] += kern_now_ns() - q0;
    return s->cb;
}

// Asynchronous replay (vk_backend.c): the value the next queued submission or present will signal. Values are handed
// out in queue order and the replay thread submits them in that order, so each vk_sync_submit gets exactly its value.
uint64_t vk_sync_reserve(void) {
    vk_sync_start();
    plat_mutex_lock(&st_lock);
    if (reserved < issued) reserved = issued;
    uint64_t v = ++reserved;
    plat_mutex_unlock(&st_lock);
    return v;
}

// A submission of the game, not the value after a present's blit.
uint64_t vk_sync_game_submit(const uint64_t *handles, int n) {
    from_game = 1;
    uint64_t f = vk_sync_submit(handles, n);
    from_game = 0;
    return f;
}

uint64_t vk_sync_submit(const uint64_t *handles, int n) {
    vk_sync_start();
    VkCtx *c = vk_ctx();
    int ss = (rt_trace & RT_TRACE_PERF) != 0;
    uint64_t q0 = ss ? kern_now_ns() : 0, q1;
    plat_mutex_lock(&sub_lock);
    uint64_t c0 = 0;
    if (ss) q1 = kern_now_ns(), __atomic_fetch_add(&ss_ns[SS_LOCK], q1 - q0, __ATOMIC_RELAXED), q0 = q1, c0 = thread_cpu_ns();
    vk_mem_dirty_submit();   // MKW_TRACE=perf: what a mirror would upload before this submit
    uint64_t fence = __atomic_load_n(&issued, __ATOMIC_ACQUIRE) + 1;
    cur_fence = fence;
    vk_mem_recording(fence);
    CmdSlot *s = take_slot(c, fence);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    cpuctr_tick(CPUCTR_REPLAY_OUT);   // MKW_CPU_COUNTERS: the replay thread outside its recordings
    uint64_t t0 = perf_begin();
    simtrace("rb", fence, (uint64_t)n, 0);   // MKW_SIMTRACE: the replay starts recording this submit
    vkBeginCommandBuffer(s->cb, &bi);
    if (vk_guard_on()) vk_guard_cb_begin(s->cb);
    vk_ts_begin(s->cb);
    rec_begin(s->cb);
    int recorded = vk_exec_record(s->cb, handles, n, fence);
    if (ss) ss_ns[SS_WALK] += kern_now_ns() - q0;
    s = &slots[cur_slot];   // the last part (vk_sync_split)
    rec_end();
    if (recorded) vk_ts_end(s->cb, fence);
    else vk_ts_drop();
    vkEndCommandBuffer(s->cb);
    perf_replay(t0);
    // MKW_TRACE_WPAGE with MKW_PROBE (diagnosis): each submission's length in ops in the window, so a write's op
    // position (vk_exec_cb.c wpage_note) reads as early or late in its submission; serial replay (MKW_REPLAY_PAR=0)
    if (cfg_get("MKW_TRACE_WPAGE") && cfg_get("MKW_PROBE") && seqwatch_probe())
        rt_log("vk: submission %llu: %llu ops, frame %llu", (unsigned long long)fence,
               (unsigned long long)vk_exec_op_pos(), (unsigned long long)vk_exec_presented);
    simtrace("re", fence, (uint64_t)recorded, 0);
    cpuctr_tick(CPUCTR_REPLAY);
    if (t0) cpuctr_add(CPUCTR_REPLAY, CPUCTR_WALL, kern_now_ns() - t0);
    if (ss) q1 = kern_now_ns(), ss_ns[SS_RECORD] += q1 - q0, q0 = q1, ss_ns[SS_RECORD_CPU] += thread_cpu_ns() - c0;
    // After the recording: the uploads it asked for (and every earlier one) precede it in queue order, behind the
    // sparse binds it made (the uploads may copy into the levels they bind).
    vk_queue_lock();
    vk_sparse_order(fence, 2);
    vk_queue_unlock();
    vk_upload_flush(0);
    if (ss) q1 = kern_now_ns(), ss_ns[SS_UPLOAD] += q1 - q0, q0 = q1;
    VkCommandBuffer pro = prologue(c, fence, 1);
    if (ss) q1 = kern_now_ns(), ss_ns[SS_PROLOGUE] += q1 - q0, q0 = q1;
    s = &slots[cur_slot];
    VkCommandBufferSubmitInfo cbi[2] = {{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = pro},
                                        {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = s->cb}};
    VkSemaphoreSubmitInfo sig[3] = {{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = c->timeline,
                                     .value = fence, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
                                    {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = part_sem,
                                     .value = part_val + 1, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT}};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                        .commandBufferInfoCount = (pro ? 1u : 0u) + (recorded ? 1u : 0u),
                        .pCommandBufferInfos = pro ? cbi : cbi + 1, .signalSemaphoreInfoCount = 3,
                        .pSignalSemaphoreInfos = sig};
    wb_wait(fence, 1);
    vk_queue_lock();
    VkSparseOrder so = vk_sparse_order(fence, 1);   // sparse binds made for it, behind every earlier submission
    VkSemaphoreSubmitInfo bw = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = so.wsem, .value = so.wait,
                                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    sig[2] = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = so.ssem,
                                     .value = so.signal, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    if (!so.ssem) si.signalSemaphoreInfoCount = 2;
    if (so.wsem && (so.wait || so.wsem != so.ssem)) si.waitSemaphoreInfoCount = 1, si.pWaitSemaphoreInfos = &bw;
    VkResult r = queue_submit(c->gfx_queue, &si);
    vk_queue_unlock();
    vk_tl_queue_submit(fence);
    __atomic_store_n(&queued, fence, __ATOMIC_RELEASE);
    if (vk_lost(r)) vk_exec_recent_log();
    if (r != VK_SUCCESS) rt_fatal("vk: vkQueueSubmit2 of value %llu failed (%d)", (unsigned long long)fence, (int)r);
    s->fence = recorded ? fence : 0;
    vk_mem_note_submit(++part_val);
    vk_mem_recording(0);
    if (vk_sim_on()) vk_sim_issue(fence);
    plat_mutex_lock(&st_lock);
    issued_part = part_val;
    if (cut_part) cuts[fence % CUTS].fence = fence, cuts[fence % CUTS].part = cut_part, cuts[fence % CUTS].at = kern_now_ns();
    if (from_game && !n && !recorded) gempty[fence % CUTS] = fence;
    cut_part = 0;
    __atomic_store_n(&issued, fence, __ATOMIC_RELEASE);
    if (gdone > done) game_reached(gdone);   // (an empty one right after what the game was told is done)
    plat_cond_broadcast(&cv_work);
    plat_mutex_unlock(&st_lock);
    static unsigned subs;
    if (++subs % 4096 == 0) {
        rec_stats_log();
        if (wb_waits || wb_skips)
            rt_log("vk: %llu parts waited %.1f ms in all for an earlier write-back, %llu found it done (MKW_WB_ORDER)",
                   (unsigned long long)wb_waits, (double)wb_ns / 1e6, (unsigned long long)wb_skips);
        wb_waits = wb_skips = wb_ns = 0;
        if (mem_fence_early)
            rt_log("vk: %llu parts waited %.1f ms in all for the GPU of a fence released early before their shadow copy "
                   "(MKW_FENCE_EARLY)", (unsigned long long)fe_waits, (double)fe_ns / 1e6);
        fe_waits = fe_ns = 0;
    }
    if (ss) {
        ss_ns[SS_QUEUE] += kern_now_ns() - q0;
        if (++ss_subs >= 1200) ss_log();
    }
    plat_mutex_unlock(&sub_lock);
    return fence;
}

static _Thread_local VkCompletionList *defer_to;

void vk_completion_defer(VkCompletionList *l) { defer_to = l; }

static void pend_add(PendQ *q, Pending p) {   // st_lock held
    if (q->head + q->n == q->cap) {
        if (q->head) {
            memmove(q->q, q->q + q->head, sizeof *q->q * (size_t)q->n);
            q->head = 0;
        } else {
            int cap = q->cap ? q->cap * 2 : 256;
            Pending *g = realloc(q->q, sizeof *g * (size_t)cap);
            if (!g) rt_fatal("vk: out of memory (completion queue)");
            q->q = g, q->cap = cap;
        }
    }
    q->q[q->head + q->n++] = p;
}

void vk_completion_add(uint64_t fence, void (*fn)(void *), void *arg) { vk_completion_ent((VkCompletionEnt){fence, fn, arg, 0}); }
void vk_completion_add_game(uint64_t fence, void (*fn)(void *), void *arg) { vk_completion_ent((VkCompletionEnt){fence, fn, arg, 1}); }

void vk_completion_ent(VkCompletionEnt e) {
    if (defer_to) {
        VkCompletionList *l = defer_to;
        if (l->n == l->cap) {
            l->cap = l->cap ? l->cap * 2 : 64;
            if (!(l->e = realloc(l->e, sizeof *l->e * (size_t)l->cap))) rt_fatal("vk: out of memory (completion list)");
        }
        l->e[l->n++] = e;
        return;
    }
    plat_mutex_lock(&st_lock);
    pend_add(e.game ? &gqueue : &queue, (Pending){e.fence, e.fn, e.arg, e.game});
    // The completion thread sleeps only while nothing is issued beyond done: a callback for a later value (the replay's,
    // for the submission it records: counter reports, freed resources) becomes due through the submit, which wakes it.
    if (e.fence <= done) plat_cond_broadcast(&cv_work);
    plat_mutex_unlock(&st_lock);
}

static int fence_wait_impl(uint64_t value, uint64_t timeout_ns, const uint64_t *at);

// The game's own waits, and waits for the game's side effects (write-backs): gdone.
static int wait_for(uint64_t value, uint64_t timeout_ns, const uint64_t *at);
int vk_sync_fence_wait(uint64_t value, uint64_t timeout_ns) { return wait_for(value, timeout_ns, &done); }
int vk_sync_game_wait(uint64_t value, uint64_t timeout_ns) { return wait_for(value, timeout_ns, &gdone); }
uint64_t vk_sync_game_done(void) { return __atomic_load_n(&gdone, __ATOMIC_ACQUIRE); }

static int wait_for(uint64_t value, uint64_t timeout_ns, const uint64_t *at) {
    uint64_t p0 = perf_begin();
    int64_t w0 = vk_tl_on() > 0 && __atomic_load_n(at, __ATOMIC_ACQUIRE) < value ? (int64_t)plat_now_ns() : 0;
    simtrace("wb", value, 0, 0);   // MKW_SIMTRACE: 0, a wait for the GPU to reach value (any thread)
    int ok = fence_wait_impl(value, timeout_ns, at);
    simtrace("we", value, 0, 0);
    if (w0) vk_tl_wait(value, w0, (int64_t)plat_now_ns());
    perf_end(PERF_FENCE, p0);
    perf_gpu_wait(p0);
    return ok;
}

// A wait that reached its limit (100 ms or more): where the value is (reserved by the replay, handed to the queue,
// reached by the GPU, released to waiters) and what the submission side was doing, to tell a GPU that has not finished
// from a submission held up (by the driver, a callback or the replay). The first 20, then one in 50.
static void stall_log(uint64_t value, uint64_t waited_ns, uint64_t res, uint64_t iss, uint64_t dn) {
    static unsigned n;
    unsigned k = __atomic_add_fetch(&n, 1, __ATOMIC_RELAXED);
    if (k > 20 && k % 50) return;
    VkCtx *c = vk_ctx();
    uint64_t gpu = 0;
    vkGetSemaphoreCounterValue(c->device, c->timeline, &gpu);
    int64_t now = (int64_t)kern_now_ns();
    int64_t qs = __atomic_load_n(&qsub_since, __ATOMIC_RELAXED), gs = __atomic_load_n(&comp_gpu_since, __ATOMIC_RELAXED);
    int64_t cs = __atomic_load_n(&comp_cb_since, __ATOMIC_RELAXED);
    void (*fn)(void *) = __atomic_load_n(&comp_cb_fn, __ATOMIC_RELAXED);
    unsigned inflight;
    int building;
    vk_pipeline_async_busy(&inflight, &building);
    char sub[48] = "idle", comp[96] = "idle";
    if (qs) snprintf(sub, sizeof sub, "in vkQueueSubmit2 for %.1f ms", (double)(now - qs) / 1e6);
    if (cs)
        snprintf(comp, sizeof comp, "in the callback build/mkw+%#llx for %.1f ms",
                 (unsigned long long)((uintptr_t)fn - plat_exe_base()), (double)(now - cs) / 1e6);
    else if (gs)
        snprintf(comp, sizeof comp, "waiting for the GPU for %.1f ms", (double)(now - gs) / 1e6);
    rt_log("vk: fence wait %u for %llu gave up after %.1f ms: reserved %llu issued %llu queued %llu gpu %llu done %llu, "
           "parts waiting %d; submit %s; completion thread %s; pipelines %u queued or building, %d workers busy", k,
           (unsigned long long)value, (double)waited_ns / 1e6, (unsigned long long)res, (unsigned long long)iss,
           (unsigned long long)vk_sync_fence_queued(), (unsigned long long)gpu, (unsigned long long)dn,
           __atomic_load_n(&pend_n, __ATOMIC_ACQUIRE), sub, comp, inflight, building);
}

static int fence_wait_impl(uint64_t value, uint64_t timeout_ns, const uint64_t *at) {
    vk_sync_start();
    plat_mutex_lock(&st_lock);
    int ok;
    uint64_t waited = 0, res = 0, iss = 0, dn = 0;
    if (value > issued && value > reserved) {
        ok = 0;   // never submitted nor queued: never reached (as in the null back end)
    } else {
        uint64_t t0 = kern_now_ns();
        int spun = 0;
        while (*at < value) {   // (at: done or gdone, which change under st_lock)
            if (at == &gdone && gnear >= value && !spun && kern_now_ns() - t0 < timeout_ns) {   // MKW_WAKE_AHEAD
                spun = 1;
                plat_mutex_unlock(&st_lock);
                uint64_t s0 = kern_now_ns();
                while (__atomic_load_n(at, __ATOMIC_ACQUIRE) < value && kern_now_ns() - s0 < NEAR_NS)
                    for (int i = 0; i < 16; i++) plat_pause();
                plat_mutex_lock(&st_lock);
                if (*at >= value) break;
            }
            if (timeout_ns < (1ull << 62)) {
                uint64_t el = kern_now_ns() - t0;
                if (el >= timeout_ns) break;
                plat_cond_wait_ns(&cv_done, &st_lock, timeout_ns - el);
            } else {
                plat_cond_wait(&cv_done, &st_lock);
            }
        }
        ok = *at >= value;
        if (!ok) waited = kern_now_ns() - t0, res = reserved, iss = issued, dn = done;
    }
    plat_mutex_unlock(&st_lock);
    if (!ok && waited >= 100000000ull) stall_log(value, waited, res, iss, dn);
    return ok;
}

uint64_t vk_sync_fence_done(void) { return __atomic_load_n(&done, __ATOMIC_ACQUIRE); }

uint64_t vk_sync_fence_queued(void) { return __atomic_load_n(&queued, __ATOMIC_ACQUIRE); }

uint64_t vk_sync_issued(void) { return __atomic_load_n(&issued, __ATOMIC_ACQUIRE); }

// MKW_FENCE_EARLY: value is recorded and its last part handed to the queue (issued moves under st_lock and broadcasts
// cv_work). A value the replay will never record (beyond what was handed out) is never reached.
int vk_sync_issued_wait(uint64_t value, uint64_t timeout_ns) {
    vk_sync_start();
    simtrace("wb", value, 2, 0);   // MKW_SIMTRACE: 2, a wait for the replay to issue value (MKW_FENCE_EARLY)
    plat_mutex_lock(&st_lock);
    uint64_t t0 = kern_now_ns();
    while (issued < value && value <= reserved) {
        uint64_t el = kern_now_ns() - t0;
        if (el >= timeout_ns) break;
        plat_cond_wait_ns(&cv_work, &st_lock, timeout_ns - el);
    }
    int ok = issued >= value;
    plat_mutex_unlock(&st_lock);
    simtrace("we", value, 2, 0);
    return ok;
}

uint64_t vk_sync_part_next(void) { return __atomic_load_n(&part_val, __ATOMIC_ACQUIRE) + 1; }

uint64_t vk_sync_issued_pair(uint64_t *part) {
    plat_mutex_lock(&st_lock);
    uint64_t f = issued;
    *part = issued_part;
    plat_mutex_unlock(&st_lock);
    return f;
}

uint64_t vk_sync_part_done(void) {
    VkCtx *c = vk_ctx();
    uint64_t v = 0;
    if (c && part_sem) vkGetSemaphoreCounterValue(c->device, part_sem, &v);
    return v;
}

void vk_sync_part_wait(uint64_t value) {
    VkCtx *c = vk_ctx();
    if (!c || !part_sem) return;
    VkSemaphoreWaitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1,
                              .pSemaphores = &part_sem, .pValues = &value};
    uint64_t p0 = perf_begin();
    if (vkWaitSemaphores(c->device, &wi, UINT64_MAX) != VK_SUCCESS) rt_fatal("vk: wait for part %llu failed", (unsigned long long)value);
    perf_end(PERF_FENCE, p0);
}

void vk_sync_finish(void) {
    vk_sync_start();
    vk_sync_fence_wait(__atomic_load_n(&issued, __ATOMIC_ACQUIRE), UINT64_MAX);
    vk_upload_flush(1);
}

void vk_sync_shutdown(void) {
    plat_mutex_lock(&start_lock);
    if (started) {
        vk_sync_finish();
        plat_mutex_lock(&st_lock);
        stop = 1;
        plat_cond_broadcast(&cv_work);
        plat_mutex_unlock(&st_lock);
        plat_thread_join(completion_thread);
        completion_thread = NULL;
        plat_mutex_lock(&st_lock);
        queue.head = queue.n = gqueue.head = gqueue.n = 0;   // callbacks of values never submitted
        memset(cuts, 0, sizeof cuts), memset(gempty, 0, sizeof gempty), gnear = 0;
        plat_mutex_unlock(&st_lock);
        plat_mutex_lock(&sub_lock);
        VkCtx *c = vk_ctx();
        if (c && cmd_pool) vkDestroyCommandPool(c->device, cmd_pool, NULL);
        vk_ts_shutdown(c);
        if (c && part_sem) vkDestroySemaphore(c->device, part_sem, NULL);
        part_sem = VK_NULL_HANDLE;
        cmd_pool = VK_NULL_HANDLE;
        free(slots);
        slots = NULL;
        nslots = 0;
        plat_mutex_unlock(&sub_lock);
        __atomic_store_n(&started, 0, __ATOMIC_RELEASE);
    }
    plat_mutex_unlock(&start_lock);
}
