"""The memo of sampled-texture descriptors (runtime/gfx/vk/exec/vk_exec_bind.c tex_info_any, MKW_TEX_MEMO), cut from the
real source with the lookup counted: a second draw with the handle gets the lookup's sampler and view without another
one; its layout follows the images in the feedback layout at each draw; the scene's draws have entries of their own, and
another resource type or a separate image is never given the first one's; a new sampler or slot generation, and an image the temporal upscaler redraws
(vk_tmp_memo_skip), are looked up again.

Usage: uv run pytest tests/runtime/gfx/vk/exec/test_vk_exec_bind_memo.py
"""

from __future__ import annotations

from pathlib import Path

import srccut

BIND = Path(__file__).resolve().parents[5] / "runtime/gfx/vk/exec/vk_exec_bind.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uintptr_t VkImage, VkImageView, VkSampler;
enum { VK_IMAGE_LAYOUT_GENERAL = 1, VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT = 9 };
typedef struct { VkSampler sampler; VkImageView imageView; int imageLayout; } VkDescriptorImageInfo;
typedef struct { int nfbl; VkImage fbl; } VkExec;
typedef struct { uint32_t type; } GfxShaderRes;
static int pd_on, ru_cap, scene_now, lookups;
static uint32_t sampler_gen = 1, slots_gen = 1;
static VkImage skip;
#define plat_cycles() 0ull
#define td_mode() 1
#define vk_tmp_hl_redo() 0
#define vk_tmp_hl_seen(i) ((void)(i))
#define vk_exec_dc_read(i) ((void)(i))
#define ru_note_tex(h, i, s) ((void)(h), (void)(i), (void)(s))
#define vk_texture_slots_gen() slots_gen
#define vk_texture_epoch() 1u
#define vk_sampler_gen() sampler_gen
#define vk_tmp_scene_draw() scene_now
#define vk_tmp_memo_skip(i) ((i) == skip)
#define vk_texture_checked(id, ep) 1
#define vk_texture_by_id_locked(id, v, hv) ((void)0)
#define cfg_get(n) NULL
#define rt_fatal(...) abort()
static uint64_t token_of(uint64_t h) { return h; }
static int slot_still(uint32_t *gen, uint64_t tok, uint64_t h, uint32_t now) { return tok == h && *gen == now; }
static int in_fbl(const VkExec *ex, VkImage i) { return ex->fbl == i; }
#include "entry.inc"
static uint64_t td_stat[7];
static void tex_lock_once(int *l) { *l = 2; }
static void tex_info_full(VkExec *ex, const GfxShaderRes *r, uint64_t h, int st, int sep, VkDescriptorImageInfo *o, VkImage *i) {
    (void)ex, (void)r, (void)h, (void)st, (void)sep, (void)o, (void)i;
}
static void tex_info_lookup(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate,
                            VkDescriptorImageInfo *out, VkImage *image, int *locked) {
    (void)storage, (void)locked;
    lookups++;
    *image = (VkImage)(h & 0xff);
    *out = (VkDescriptorImageInfo){100 * sampler_gen + (VkSampler)scene_now, 1000 * r->type + (h & 0xff) + (separate ? 500 : 0),
                                   ex->nfbl && in_fbl(ex, *image) ? 9 : 1};
}
#include "any.inc"
static VkExec ex;
static void draw(const char *what, uint64_t h, uint32_t type, int separate) {
    GfxShaderRes r = {type};
    VkDescriptorImageInfo o;
    memset(&o, 0xee, sizeof o);
    int locked = 0, n = lookups;
    VkImage i = tex_info_any(&ex, &r, h, 0, separate, &o, &locked);
    printf("%s: image %d sampler %d view %d layout %d lookups %d\n", what, (int)i, (int)o.sampler, (int)o.imageView, o.imageLayout,
           lookups - n);
}
int main(void) {
    TD = aligned_alloc(64, sizeof *TD * TD_N);
    memset(TD, 0, sizeof *TD * TD_N);
    draw("first", 0x700000005, 1, 0);
    draw("again", 0x700000005, 1, 0);
    ex.nfbl = 1, ex.fbl = 5;
    draw("feedback", 0x700000005, 1, 0);
    ex.nfbl = 0;
    draw("after", 0x700000005, 1, 0);
    draw("type", 0x700000005, 2, 0);
    draw("separate", 0x700000005, 1, 1);
    draw("back", 0x700000005, 1, 0);   // the other type and separate image now have their own entries
    scene_now = 1;
    draw("scene", 0x700000005, 1, 0);
    scene_now = 0;
    draw("kept", 0x700000005, 1, 0);
    sampler_gen = 2;
    draw("sampler", 0x700000005, 1, 0);
    slots_gen = 2;
    draw("slot", 0x700000005, 1, 0);
    skip = 6;
    draw("skipped", 0x700000006, 1, 0);
    draw("skipped", 0x700000006, 1, 0);
}
"""


def test_the_memo(tmp_path: Path) -> None:
    cuts = {
        "entry.inc": srccut.between(BIND, "#define TD_N", "_Thread_local uint64_t td_stat[7];"),
        "any.inc": srccut.function(BIND, "static VkImage tex_info_any("),
    }
    out = srccut.run(srccut.build(tmp_path, HARNESS, cuts, flags=("-std=gnu11", "-Wall"))).stdout.splitlines()
    assert out == [
        "first: image 5 sampler 100 view 1005 layout 1 lookups 1",
        "again: image 5 sampler 100 view 1005 layout 1 lookups 0",
        "feedback: image 5 sampler 100 view 1005 layout 9 lookups 0",
        "after: image 5 sampler 100 view 1005 layout 1 lookups 0",
        "type: image 5 sampler 100 view 2005 layout 1 lookups 1",
        "separate: image 5 sampler 100 view 1505 layout 1 lookups 1",
        "back: image 5 sampler 100 view 1005 layout 1 lookups 0",
        "scene: image 5 sampler 101 view 1005 layout 1 lookups 1",
        "kept: image 5 sampler 100 view 1005 layout 1 lookups 0",
        "sampler: image 5 sampler 200 view 1005 layout 1 lookups 1",
        "slot: image 5 sampler 200 view 1005 layout 1 lookups 1",
        "skipped: image 6 sampler 200 view 1006 layout 1 lookups 1",
        "skipped: image 6 sampler 200 view 1006 layout 1 lookups 1",
    ]
