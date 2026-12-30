// MKW_TEX_APART (default 0; 1; "ab"): a texture that a replay chunk samples for the first time is made and uploaded
// without the texture lock.
// Why: the check ahead of the chunks (vk_texture_precheck_batch) makes what the submission's slots hold when it runs. The
// game registers more while the submission is recorded, and the chunk that samples one of those made its image and wrote
// its staging copy (the ASTC alpha scan and hash, the layouts, the row copy) with tex_lock held exclusive, which every
// lookup of every other chunk needs: with 24 karts on Moo Moo Meadows chunks slept 2.5 ms for each other in the slowest
// tenth of the frames, 0.2 in the middle ones, at 0.11 ms a hold (median), 1.6 at most (30/12/2026).
//
// How: under the lock the storage's address is noted as being made. The image is then made and uploaded outside it, on
// the path of the prefetch thread (tex_pf_thread: staging of its own, the upload lock only to record the copy, no memory
// freed for others), where nobody sees it, and goes into the cache under the lock again, as entry_of puts one there. A
// thread that needs a texture at that very address waits for it; everyone else goes on. The copy is in the open upload
// batch before the chunk ends, and a part goes to the queue after that batch (vk_sync.c), as with the lock.
// Left to the way it was: an address with a live entry or with anything the GPU drew (entry_of follows or copies it),
// the button icon sheet (vk_tex_glyph.c keeps its images under the lock), storage without a write watch, and whatever
// fails here for want of memory.
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_tex.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_tex_internal.h"
#include "ui/glyphs/glyphs.h"
#include "platform/platform.h"

#define MAKERS 16                     // one a recording thread
static uint64_t making[MAKERS];       // tex_lock: storage addresses being made; 0: free
static PlatCond made = PLAT_COND_INIT;   // with tex_lock: one of them is done
static uint64_t n_made, n_back, n_wait, ns_made, ns_wait;   // tex_lock

static int apart_on(void) {
    static int mode = -1;
    if (mode < 0) {
        int m = rt_knob("TEX_APART", "0");
        if (m && (vk_astc_mode() == VK_ASTC_CHECK || vk_texpre_on())) {   // as the prefetch: they upload in order
            rt_log("vk: MKW_TEX_APART off: not with MKW_ASTC=check or MKW_TEXPRE");
            m = 0;
        }
        if (m) rt_log("vk: textures first sampled in a replay chunk are made without the texture lock%s (MKW_TEX_APART)",
                      m == 2 ? " in the B blocks" : "");
        mode = m;
    }
    return RT_KNOB_ON(mode);
}

// tex_lock held: t would become a new entry that only its storage's bytes fill (slot_resolve and entry_of).
static int new_from_storage(const tex_t *t, const TexKey *k) {
    const nvn_texdesc *d = &t->d;
    if (tex_alias < 0 || !t->mem || !t->L.size || d->target == NVN_TEXTURE_TARGET_BUFFER || d->samples > 1 ||
        (d->flags & NVN_TEXTURE_FLAGS_SPARSE) || nvn_tex_is_linear(d) || nvn_gpu_only(k->addr) || !tex_mirrored(t) ||
        glyphs_may_be(d->format, (uint32_t)d->width, (uint32_t)d->height))
        return 0;
    if (nvn_hm_get(&by_key, k)) return 0;
    for (const Tex *p = nvn_hm_get(&by_addr, &k->addr); p; p = p->next_at)
        if (!p->released || p->pub.gpu_owned || p->gpu_dirty) return 0;
    return 1;
}

static int making_at(uint64_t addr) {
    for (int i = 0; i < MAKERS; i++) if (making[i] == addr) return i;
    return -1;
}

// tex_lock held (once) and slots_lock: t is the texture of a slot a chunk is about to resolve. 1: both locks were let go
// and taken again meanwhile, so the caller looks everything up again; the texture is there now, unless it failed here.
// 0: nothing was done, and the caller makes it as before.
int tex_apart(const tex_t *t) {
    if (!vk_exec_in_chunk() || !apart_on() || tex_excl_depth != 1 || vk_guard_on()) return 0;
    TexKey k;
    make_key(t, &k);
    if (!new_from_storage(t, &k)) return 0;
    if (making_at(k.addr) >= 0) {
        uint64_t w0 = plat_now_ns();
        unlock_slots();
        while (making_at(k.addr) >= 0) plat_cond_wait(&made, &tex_lock);
        n_wait++, ns_wait += plat_now_ns() - w0;
        lock_slots();
        return 1;
    }
    int at = making_at(0);
    if (at < 0) return 0;
    making[at] = k.addr;
    const tex_t own = *t;   // the slot may be registered again meanwhile
    const uint32_t ep = submit_epoch;
    unlock_slots();
    unlock();

    uint64_t t0 = plat_now_ns();
    uint32_t gen = 0;
    Tex *e = NULL;
    int ok = 0;
    if (vk_mem_changed_snap(k.addr, own.L.size, 0, ep, &gen) >= 0) {   // before the storage is read (make_fresh_snap)
        const int was = tex_pf_thread;
        tex_pf_thread = 1, tex_pf_failed = 0;
        if ((e = create_tex(&own, &k, 0))) {
            e->wgen = gen;
            if (e->pub.mirrored && !e->pub.gpu_owned) upload_first(e);
            ok = !tex_pf_failed && e->uploaded;
        }
        tex_pf_thread = was;
    }

    lock();
    lock_slots();
    making[at] = 0;
    plat_cond_broadcast(&made);
    ns_made += plat_now_ns() - t0;
    if (ok && new_from_storage(&own, &k)) {   // as entry_of: what was released at the address makes room for it
        for (Tex *p = nvn_hm_get(&by_addr, &k.addr), *nx; p; p = nx) nx = p->next_at, destroy_idle(p);
        e->checked = e->seen = submit_epoch;
        e->next_at = NULL;
        nvn_hm_put(&by_addr, &k.addr, e);
        nvn_hm_put(&by_key, &k, e);
        tex_gen_bump(k.addr);
        perf_count(PERF_CNT_TEX_NEW);
        if (++n_made % 1024 == 0)
            rt_log("vk: %llu textures made without the texture lock, %.3f ms each; %llu left to the lock after all, %llu waits "
                   "for one being made, %.1f ms (MKW_TEX_APART)", (unsigned long long)n_made, ns_made / 1e6 / (double)n_made,
                   (unsigned long long)n_back, (unsigned long long)n_wait, ns_wait / 1e6);
        return 1;
    }
    n_back++;
    if (e) {   // no memory, or the address has an entry by now: nothing named this one but the upload batch
        tex_twin_destroy(e);
        tex_defer_image(e);
        free(e->gpu_base);
        free(e);
    }
    return 1;
}
