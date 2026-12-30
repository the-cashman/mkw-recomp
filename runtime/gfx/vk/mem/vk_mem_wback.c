#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_pool_index.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_mem_internal.h"
#include "platform/platform.h"

// ---------------------------------------------------------------- GPU writes into shadow pools (vk_mem_shadow.c)
// The replay notes each GPU write into CPU-visible memory at record time (vk_mem_gpu_pending) and reports it at the
// fence (vk_gpu_written), which copies those bytes back into guest memory. Until then the shadow syncs skip them: a
// page the CPU and the GPU both write keeps the GPU's bytes. Merged by bytes instead where the range has a base
// (vk_mem_merge.c).
SRange *spend;
int nspend;
static int cspend;
static SRange *snew;                              // touch_lock: GPU writes noted while recording, not in spend yet
static int nsnew, csnew;
uint64_t s_part = 1;                              // syncs so far, +1: the part being recorded
uint64_t s_wb_bytes;
int32_t n_mbase;
int n_want;
volatile int32_t want_new;
int merge_mode = -1;                              // MKW_SHADOW_MERGE (default 1; "ab")
int read_traps;                                   // MKW_READ_TRAPS (default 1): GPU writes reach guest memory on access
int wb_defer;                                     // MKW_SHADOW_WB_DEFER (default 1; "ab"): vk_gpu_written below

// Fences whose write-back found shadow_lock taken (MKW_SHADOW_WB_DEFER): their ranges leave spend at the next taker
// that reads it. The completion thread waited there for a shadow sync's write-watch queries, ~25 waits of ~1 ms per s
// of race (aq-on2, 06/11/2026), so the fence was done that much later. Until a range leaves, syncs skip it: the same
// as when the fence waited for the sync to end.
typedef struct { uint64_t lo, hi, wb; } SDone;
static SDone *sdone;
static int nsdone, csdone;
static volatile int32_t sdone_n;                  // nsdone, read without the lock
static PlatMutex sdone_lock = PLAT_MUTEX_INIT;    // after shadow_lock

// The oldest pending write of [lo, hi): fences complete in order, so it is the one a write-back reports. -1: none.
static int spend_oldest(uint64_t lo, uint64_t hi) {   // shadow_lock held
    int k = -1;
    for (int i = spend_next(0, lo, hi); i < nspend; i = spend_next(i + 1, lo, hi))
        if (spend[i].lo == lo && spend[i].hi == hi && (k < 0 || spend[i].fence < spend[k].fence)) k = i;
    return k;
}

// The next pending write from index i on that overlaps [a, b), nspend when there is none. shadow_lock held.
// Beside spend, sbox holds each range's ends in 512-byte steps (box, which keeps the order; past 2^40 they are all the
// last step): 8 bytes a range in place of SRange's 96, and a loop the compiler makes a vector one. What it lets through is
// asked of the range itself. Rainbow Road with 24 karts notes ~840 ranges a frame, ~4 KiB each, just before the first
// part's sync, which asked for each of them twice whether another overlaps it: ~1.2 ms a frame of the replay thread for
// 3 MiB of bases, the GPU waiting for that part (Ryzen 7 5700X3D, 30/12/2026).
// MKW_SPEND_BOX (default 1; 0: each range itself, as before; "ab").
typedef struct { int32_t lo[16], hi[16]; } SBox;
static SBox *sbox;
static int csbox;
static int spend_box = -1;

static int32_t box(uint64_t x) { return x >> 9 > INT32_MAX ? INT32_MAX : (int32_t)(x >> 9); }

static void sbox_set(int i) {
    while (csbox <= i / 16) {
        int old = csbox;
        vk_mem_grow((void **)&sbox, &csbox, sizeof *sbox);
        // spend_next checks all 16 lanes, even in a box that has never been full.
        memset(sbox + old, 0, (size_t)(csbox - old) * sizeof *sbox);
    }
    sbox[i / 16].lo[i % 16] = box(spend[i].lo), sbox[i / 16].hi[i % 16] = box(spend[i].hi);
}

int spend_next(int i, uint64_t a, uint64_t b) {
    if (spend_box < 0) spend_box = rt_knob("SPEND_BOX", "1");
    int on = RT_KNOB_ON(spend_box);
    int32_t qa = box(a), qb = box(b);
    while (i < nspend) {
        int end = (i | 15) + 1;
        if (on) {
            const SBox *s = &sbox[i / 16];
            int32_t hit = 0;   // (over all 16: those before i and past nspend only cost a look)
            for (int k = 0; k < 16; k++) hit |= (s->lo[k] <= qb) & (s->hi[k] >= qa);
            if (!hit) { i = end; continue; }
        }
        if (end > nspend) end = nspend;
        for (; i < end; i++)
            if (spend[i].lo < b && spend[i].hi > a) return i;
    }
    return nspend;
}

static void spend_remove(uint64_t lo, uint64_t hi) {   // shadow_lock held
    int i = spend_oldest(lo, hi);
    if (i < 0) return;
    if (spend[i].mbase) n_mbase--;
    free(spend[i].base);
    if (spend[i].lazy) lazy_free(spend[i].lazy);
    else free(spend[i].mbase);
    if (i != --nspend) spend[i] = spend[nspend], sbox_set(i);
}

// The recording threads note their writes under touch_lock only: under shadow_lock they waited for the early thread's
// copies.
void spend_take_locked(void) {
    for (int i = 0; i < nsnew; i++) {
        if (nspend == cspend) vk_mem_grow((void **)&spend, &cspend, sizeof *spend);
        spend[nspend] = snew[i], sbox_set(nspend), nspend++;
        if (snew[i].merge) n_want++;
    }
    __atomic_store_n(&nsnew, 0, __ATOMIC_RELEASE);
}

void spend_take(void) {
    if (!__atomic_load_n(&nsnew, __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&touch_lock);
    spend_take_locked();
    plat_mutex_unlock(&touch_lock);
}

void sdone_drain(void) {
    spend_take();   // a fence's ranges are in spend before they leave it
    if (!__atomic_load_n(&sdone_n, __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&sdone_lock);
    for (int i = 0; i < nsdone; i++) spend_remove(sdone[i].lo, sdone[i].hi), s_wb_bytes += sdone[i].wb;
    nsdone = 0;
    __atomic_store_n(&sdone_n, 0, __ATOMIC_RELEASE);
    plat_mutex_unlock(&sdone_lock);
}

void wback_reset(void) {
    plat_mutex_lock(&sdone_lock);
    plat_mutex_lock(&touch_lock);
    nsnew = 0;
    plat_mutex_unlock(&touch_lock);
    nspend = nsdone = 0;
    __atomic_store_n(&sdone_n, 0, __ATOMIC_RELEASE);
    plat_mutex_unlock(&sdone_lock);
}

int vk_mem_gpu_may_write(uint64_t addr, uint64_t size) {
    if (!shadow_live) return 1;   // imported pools: nothing tells
    plat_mutex_lock(&shadow_lock);
    sdone_drain();
    int hit = spend_next(0, addr, addr + size) < nspend;
    plat_mutex_unlock(&shadow_lock);
    return hit;
}

// MKW_WB_ORDER (default 1; "ab"): a write-back copies the GPU's bytes from the live shadow once its fence is reached,
// on the completion thread, and the GPU is by then running the next submission. One that writes the same bytes hands
// guest memory its half-done state: a dispatch clears counters another one adds to (34331 and 34334, the clouds), and
// guest memory gets the zeros (tdry1: ~9.5 write-backs a frame with the next writer of their pages queued, over a dozen
// pages; tnone1, the clouds gone for a frame). On the console the bytes are read where the GPU left them. Here a part
// writing a page whose earlier writer's write-back is still to come is handed to the queue once that write-back ran:
// the replay thread waits for it (vk_sync.c wb_wait; a GPU wait made RADV defer the queue's work, tdiff1).
// Per guest page, the newest submission writing it into a shadow: a directory of 4 KiB leaves of 512 pages (2 MiB of
// guest addresses each), each made on the first write into its range. The flat table was RT_ADDRESS_LIMIT / 4 KiB
// pages x 8 bytes = 1 GiB, which Linux maps lazily but Windows commits whole (plat_mem_alloc) as soon as one pool falls
// back to a shadow (an import the driver refuses, #438, #677; MKW_SHADOW=1): at the title with MKW_SHADOW=1 it was a
// fifth private 1 GiB reservation committed whole beside the driver's four, gone with the leaves (RTX 3080 Ti,
// 23/11/2026). Recording threads reach the first note together: the directory is made once under wb_init_lock and
// published before wb_order, and a leaf is installed once.
#define WB_LEAF 512u
static uint64_t **wb_dir;    // RT_ADDRESS_LIMIT / 2 MiB leaves, NULL until written; set before wb_order
static uint64_t wb_need;     // the newest earlier writer the part being recorded must wait for (atomic max)
// The same for the bytes the GPU writes into a merged mirror (S_LATE): they reach the shadow with the merge, in the
// submission's last part or one its early pages go with (vk_mem_mirror_early), so only that part waits. With the game
// ahead (MKW_FENCE_EARLY) a frame's first dispatches rewrite what the frame before wrote: held for its write-back, every
// part of the frame waited for the GPU to finish the one before and the completion thread to copy it back.
static uint64_t wb_need_late;
static int wb_order = -1;    // MKW_WB_ORDER once wb_init ran
static PlatMutex wb_init_lock = PLAT_MUTEX_INIT;

static int wb_init(void) {
    plat_mutex_lock(&wb_init_lock);
    int o = __atomic_load_n(&wb_order, __ATOMIC_ACQUIRE);
    if (o < 0) {
        o = rt_knob("WB_ORDER", "1");
        uint64_t **d = o ? calloc(RT_ADDRESS_LIMIT / 0x1000 / WB_LEAF, sizeof *d) : NULL;
        int lost = o && !d;
        if (lost) o = 0;
        __atomic_store_n(&wb_dir, d, __ATOMIC_RELEASE);
        __atomic_store_n(&wb_order, o, __ATOMIC_RELEASE);
        rt_log("mem: a submission writing bytes of an earlier one waits for its write-back %s (MKW_WB_ORDER)",
               lost ? "off: no memory for its page table" : o == 2 ? "in the B blocks" : o ? "on" : "off");
    }
    plat_mutex_unlock(&wb_init_lock);
    return o;
}

static uint64_t *wb_leaf(uint64_t page) {
    uint64_t **slot = &wb_dir[page / WB_LEAF], *l = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (l) return l;
    uint64_t *n = calloc(WB_LEAF, sizeof *n);
    if (!n) return NULL;
    if (__atomic_compare_exchange_n(slot, &l, n, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return n;
    free(n);   // another thread installed one first: l holds it
    return l;
}

uint64_t vk_mem_wb_need_take(uint64_t fence, int last) {
    uint64_t n = __atomic_exchange_n(&wb_need, 0, __ATOMIC_ACQ_REL);
    if (last) {
        uint64_t l = __atomic_exchange_n(&wb_need_late, 0, __ATOMIC_ACQ_REL);
        if (l > n) n = l;
    }
    return n < fence ? n : 0;
}

static void wb_order_note(uint64_t addr, uint64_t size, uint64_t fence, int late) {
    int o = __atomic_load_n(&wb_order, __ATOMIC_ACQUIRE);
    if (o < 0) o = wb_init();
    if (!o || !fence || addr + size > RT_ADDRESS_LIMIT) return;
    uint64_t need = 0;
    for (uint64_t p = addr >> 12; p <= (addr + size - 1) >> 12; p++) {
        uint64_t *leaf = wb_leaf(p);
        if (!leaf) {   // out of memory: this page waits for no earlier writer, as with MKW_WB_ORDER=0
            static volatile int32_t told;
            if (!plat_xchg32(&told, 1))
                rt_log("mem: MKW_WB_ORDER: out of memory for a page table; some pages go unordered");
            continue;
        }
        uint64_t old = __atomic_exchange_n(&leaf[p % WB_LEAF], fence, __ATOMIC_RELAXED);
        if (old && old < fence && old > need) need = old;
    }
    if (!need || !RT_KNOB_ON(wb_order)) return;
    uint64_t *w = late ? &wb_need_late : &wb_need;
    for (uint64_t cur = __atomic_load_n(w, __ATOMIC_RELAXED); cur < need;)
        if (__atomic_compare_exchange_n(w, &cur, need, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) break;
}

void vk_mem_gpu_pending(uint64_t addr, uint64_t size) {
    mem_early_gpu_wrote(addr, size, vk_exec_recording_fence());   // MKW_EARLY_READ
    if (!shadow_live || !size) return;
    uint8_t *base = lost_base(addr, size);
    if (merge_mode < 0) {
        merge_mode = rt_knob("SHADOW_MERGE", "1");
        rt_log("mem: shadow merged by bytes %s (MKW_SHADOW_MERGE)", merge_mode == 2 ? "in the B blocks" : merge_mode ? "on" : "off");
    }
    PoolRec *r = NULL;
    if (RT_KNOB_ON(merge_mode)) {   // the record lives while its shadow does; shadow_forget drops it from spend
        plat_mutex_lock_shared(&pool_lock);
        const pidx_ent *e = pidx_find(&pool_index, addr, size);
        r = e ? e->buf : NULL;
        plat_mutex_unlock_shared(&pool_lock);
    }
    int late = r && r->smap && mem_early_part_on() > 0 && vk_mem_mirror_took(addr, size);
    if (r && r->smap) wb_order_note(addr, size, vk_exec_recording_fence(), late);
    plat_mutex_lock(&touch_lock);
    if (nsnew == csnew) vk_mem_grow((void **)&snew, &csnew, sizeof *snew);
    snew[nsnew] = (SRange){.lo = addr, .hi = addr + size, .fence = vk_exec_recording_fence(), .part = late ? S_LATE : s_part,
                           .pool = r, .base = base, .merge = r && r->smap, .late = (uint8_t)late, .tnote = qpc()};
    __atomic_store_n(&nsnew, nsnew + 1, __ATOMIC_RELEASE);
    int wake = 0;
    if (r && r->smap && early_mode > 0 && !__atomic_load_n(&want_new, __ATOMIC_RELAXED)) {
        __atomic_store_n(&want_new, 1, __ATOMIC_RELAXED);
        wake = touch_waker();
    }
    plat_mutex_unlock(&touch_lock);
    touch_signal(wake);
}

void vk_gpu_written(uint64_t addr, uint64_t size) {
    if (shadow_live && size) {
        plat_mutex_lock_shared(&pool_lock);
        const pidx_ent *e = pidx_find(&pool_index, addr, size);
        PoolRec *r = e ? e->buf : NULL;
        // The copy runs without shadow_lock: the range stays in spend (GPU writes not copied back) until it is done, so
        // shadow syncs skip it meanwhile. Under the lock, a 17 MB write-back held the replay's address resolution
        // (shadow_touch) and this fence's waiters for its whole length (stacks of live35, 01/11/2026).
        // With read traps the pages take the bytes when the game touches them (memory.c), not all of them here.
        uint64_t wb = 0;   // trapped ranges count when filled (read traps below)
        if (r && r->smap && addr >= r->import_lo && addr + size <= r->import_hi) {
            shadow_inval(r, addr, addr + size);   // the GPU's bytes, read below or by a read trap later
            // The bases leave their entry here, before the copy changes guest memory. Without any, no lock: the
            // completion thread waited for syncs on it (MKW_SHADOW_WB_DEFER).
            uint8_t *base = NULL, *mbase = NULL;
            LazyBase *lazy = NULL;
            uint64_t wf = 0;   // the fence written back
            if (lost_on > 1 || __atomic_load_n(&n_mbase, __ATOMIC_ACQUIRE)) {
                plat_mutex_lock(&shadow_lock);
                spend_take();
                int i = spend_oldest(addr, addr + size);
                if (i >= 0) base = spend[i].base, mbase = spend[i].mbase, lazy = spend[i].lazy, wf = spend[i].fence,
                            spend[i].base = spend[i].mbase = NULL, spend[i].lazy = NULL;
                if (mbase) n_mbase--;
                plat_mutex_unlock(&shadow_lock);
            }
            if (base && mbase) free(base);   // merged: the write-back reverts nothing
            else if (base) lost_writeback(addr, size, r->smap + (addr - r->import_lo), base);
            int copied = 0;
            if (mbase) {   // merged: the GPU's bytes now, the CPU's stay
                mem_early_wb_check(addr, size, wf);   // MKW_EARLY_READ_DRY: a later writer running meanwhile
                uint64_t mask[MAP_WORDS];
                int known = size <= MERGE_MAX && mmerge_map(r, addr, size, wf, mask, MAP_WORDS);
                wb = merge_back(addr, size, r->smap + (addr - r->import_lo), mbase, lazy, known ? mask : NULL);
                if (lazy) lazy_free(lazy);
                else free(mbase);
                if (watch_hi) watch_event("write-back merged", addr, addr + size, 0, wb);
            } else if ((copied = !read_traps || !mem_trap(addr, size, r->smap + (addr - r->import_lo)))) {
                mem_thaw(addr, size);
                memcpy((void *)(uintptr_t)addr, r->smap + (addr - r->import_lo), size);
                wb = size;
                if (watch_hi) watch_event("write-back copied", addr, addr + size, 0, wb);
            } else if (watch_hi) watch_event("write-back trapped", addr, addr + size, 0, size);
        }
        if (r) vk_pool_diag_note(r->flags, 2, wb);
        int defer = RT_KNOB_ON(wb_defer);
        if (defer && !plat_mutex_trylock(&shadow_lock)) {
            plat_mutex_lock(&sdone_lock);
            if (nsdone == csdone) vk_mem_grow((void **)&sdone, &csdone, sizeof *sdone);
            sdone[nsdone++] = (SDone){addr, addr + size, wb};
            __atomic_store_n(&sdone_n, nsdone, __ATOMIC_RELEASE);
            plat_mutex_unlock(&sdone_lock);
        } else {
            if (!defer) plat_mutex_lock(&shadow_lock);
            sdone_drain();
            spend_remove(addr, addr + size);
            s_wb_bytes += wb;
            plat_mutex_unlock(&shadow_lock);
        }
        plat_mutex_unlock_shared(&pool_lock);
    }
    vk_gpu_written_stamp(addr, size);
}

// MKW_EARLY_PART (vk_mem_mirror_early): merges of guest ranges sent with a part before the submission's last one. The last
// ones by fence, for vk_mem_wb_page.
#define SENT_FENCES 4
static struct { uint64_t fence, (*r)[2]; int n, cap; } sent[SENT_FENCES];   // shadow_lock

// 1 when the merge of [lo, hi) may go with a part of fence sent now: no write-back of an earlier submission is pending
// under fence's writes there, but for bytes the game took ahead of that submission's fence (vk_mem_wb_page). The merge
// changes the shadow such a write-back copies from, and the bases taken with it (vk_mem_late_send) must hold its bytes.
int vk_mem_late_ready(uint64_t lo, uint64_t hi, uint64_t fence) {
    int ok = 1;
    plat_mutex_lock(&shadow_lock);
    sdone_drain();
    for (int i = spend_next(0, lo, hi); i < nspend && ok; i = spend_next(i + 1, lo, hi)) {
        const SRange *e = &spend[i];
        if (e->fence != fence) continue;
        for (int j = spend_next(0, e->lo, e->hi); j < nspend && ok; j = spend_next(j + 1, e->lo, e->hi)) {
            const SRange *o = &spend[j];
            if (o->fence >= fence) continue;
            uint64_t a = o->lo > e->lo ? o->lo : e->lo, b = o->hi < e->hi ? o->hi : e->hi;
            ok = a >= o->dlo && b <= o->dhi;
        }
    }
    plat_mutex_unlock(&shadow_lock);
    return ok;
}

// The merges of [r[i][0], r[i][1]) go with the part of fence sent next: its pending writes there are the GPU's from now
// on, against the shadow as it is now. Replay thread, before the part is submitted.
void vk_mem_late_send(const uint64_t (*r)[2], int n, uint64_t fence) {
    plat_mutex_lock(&shadow_lock);
    sdone_drain();
    for (int i = 0; i < nspend; i++) {
        SRange *e = &spend[i];
        int hit = 0;
        for (int k = 0; k < n && !hit && e->part == S_LATE && e->fence == fence; k++) hit = r[k][0] < e->hi && r[k][1] > e->lo;
        if (!hit) continue;
        if (!e->btried) take_base(i);
        e->part = s_part - 1;   // of a part already sent
    }
    __typeof__(sent[0]) *s = &sent[fence % SENT_FENCES];
    if (s->fence != fence) s->fence = fence, s->n = 0;
    while (s->cap < s->n + n) vk_mem_grow((void **)&s->r, &s->cap, sizeof *s->r);
    memcpy(s->r + s->n, r, sizeof *r * (size_t)n), s->n += n;
    plat_mutex_unlock(&shadow_lock);
}

// shadow_lock held: fence's bytes of [lo, hi) into guest memory, their merge done; 0: a range over them has no base.
static int wb_ahead(uint64_t lo, uint64_t hi, uint64_t fence) {
    for (int i = spend_next(0, lo, hi); i < nspend; i = spend_next(i + 1, lo, hi)) {
        SRange *e = &spend[i];
        if (e->fence != fence) continue;
        if (!e->pool || !e->mbase || e->part == S_LATE) return 0;
        uint64_t a = e->lo > lo ? e->lo : lo, b = e->hi < hi ? e->hi : hi;
        const uint8_t *s = e->pool->smap + (a - e->pool->import_lo);
        uint8_t *base = e->mbase + (a - e->lo);
        shadow_inval(e->pool, a, b);
        if (e->lazy) lazy_materialize(e->lazy, a, b);
        s_wb_bytes += merge_back(a, b - a, s, base, NULL, NULL);
        memcpy(base, s, b - a);   // the fence's write-back finds nothing changed: the CPU's writes from now on stay
        if (e->lazy && lazy_check(e->lazy)) memcpy(lazy_check(e->lazy) + (a - e->lo), s, b - a);
        if (e->dhi <= e->dlo) e->dlo = a, e->dhi = b;
        else if (a <= e->dhi && b >= e->dlo) e->dlo = a < e->dlo ? a : e->dlo, e->dhi = b > e->dhi ? b : e->dhi;
    }
    return 1;
}

// The part with fence's last write of guest page is done and a game thread waits to read it (memory_early_sub.c): the
// ranges merged at a part that cover the page go into guest memory now, whole, so the next submission's may go with its
// part (vk_mem_late_ready). 0: not possible (no such range, no base, or the completion thread is writing it back): the
// caller waits for the fence.
int vk_mem_wb_page(uint64_t page, uint64_t fence) {
    int ok = 0;
    plat_mutex_lock_shared(&pool_lock);
    plat_mutex_lock(&shadow_lock);
    sdone_drain();
    const __typeof__(sent[0]) *s = &sent[fence % SENT_FENCES];
    for (int k = 0; s->fence == fence && k < s->n; k++)
        if (s->r[k][0] < page + 0x1000 && s->r[k][1] > page && !(ok = wb_ahead(s->r[k][0], s->r[k][1], fence))) break;
    if (ok) ok = wb_ahead(page, page + 0x1000, fence);   // (what of the page those ranges do not cover: nothing changed)
    plat_mutex_unlock(&shadow_lock);
    plat_mutex_unlock_shared(&pool_lock);
    return ok;   // (the pages are stamped at the fence)
}
