"""Chunks that begin between the layers of a depth image (MKW_REPLAY_PAR_LAYERS), cut from the real sources: the walk's
prediction of the layers cleared ahead (vk_exec_par.c lay_clear, lay_drops, lay_trim) with the clears as recorded
(vk_exec_clear.c dc_layered). The game clears its 3-layer shadow map layer by layer and the first clear clears every
layer, so a chunk that begins at a later layer must know which are cleared: one cleared twice wipes the casters drawn
in it, one not cleared keeps the last frame's.

Random sequences of layer changes, clears, draws and copies are recorded whole and cut where the walk cuts (before a
target change, after a draw). The clear of every layer takes for granted that each layer it wipes gets its own clear
before anything is drawn in it (dc_layered's comment): where the sequence keeps to that, every layer must end as the
console leaves it, each clear its own layer, uncut and with any cuts.

Usage: uv run pytest tests/runtime/gfx/vk/exec/test_vk_exec_par_layers.py
"""

from __future__ import annotations

from pathlib import Path

import pytest
import srccut

EXEC = Path(__file__).resolve().parents[5] / "runtime/gfx/vk/exec"
PAR, CLEAR, INTERNAL = EXEC / "vk_exec_par.c", EXEC / "vk_exec_clear.c", EXEC / "vk_exec_internal.h"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t VkImage;
typedef uint32_t VkImageAspectFlags;
typedef struct { float depth; uint32_t stencil; } VkClearDepthStencilValue;
typedef struct { uint32_t aspectMask, baseMipLevel, levelCount, baseArrayLayer, layerCount; } VkImageSubresourceRange;
enum { VK_NULL_HANDLE, VK_IMAGE_ASPECT_DEPTH_BIT = 2, VK_IMAGE_ASPECT_STENCIL_BIT = 4, VK_IMAGE_LAYOUT_GENERAL = 1, VK_CRUMB_OP = 0 };
enum { OP_COPY_B2B = 1, OP_COPY_B2T, OP_COPY_T2B, OP_COPY_T2T, OP_CLEAR_TEX, OP_SIGNAL_EVENT, OP_REPORT_COUNTER,
       OP_RESET_COUNTER, OP_RENDER_ENABLE, OP_RENDER_COND, OP_CLEAR_BUF };
typedef struct { VkImage image; uint32_t layers, levels; int bound; } VkTexImage;
typedef struct { VkImage image; const VkTexImage *img; const void *tex; uint32_t base_layer, layers, width, height; } VkExecTarget;
typedef struct { int render_disabled, cb, recorded; } VkExec;
typedef struct { float depth; int depth_mask; } p_clear_ds;
typedef struct { VkImage img; uint32_t pending; float depth; } VkExecLayers;
#define EXEC_SHARED
#define _Thread_local
#define rt_log(...) ((void)0)
#define vk_exec_barrier(ex) ((void)(ex))
#define vk_crumb_op(...) 0
#define vk_crumb_end(...) ((void)0)
#define ph_cleared(...) ((void)0)
#define vk_texture_gpu_written(t) ((void)(t))
#define vk_exec_layers_mode() 1
static uint64_t dc_cnt[4], dc_mid, vk_exec_presented;
static uint32_t all_clears;
static int wiped[3], broken;   // layers a clear of every layer wiped, their own clear to come; one drawn in or left so
static char mem[3][64];   // each layer's bytes, as the last clear and the draws since
static void vkCmdClearDepthStencilImage(int cb, VkImage i, int l, const VkClearDepthStencilValue *v, int n, const VkImageSubresourceRange *r) {
    (void)cb, (void)i, (void)l, (void)n, (void)r;
    all_clears++;
    for (int k = 0; k < 3; k++) strcpy(mem[k], v->depth != 0 ? "c" : "z"), wiped[k] = 1;
}
#include "dc.inc"
ExecDC DC;
#include "layered.inc"
enum { MAXC = 64 };
static struct {
    struct { int dimg0; } ch[MAXC];
    int nch, ndimg, wdrew;
    VkImage dimg[4], wdimg;
    VkExecLayers lay;
    uint32_t lay_done, wdbits, wdlayers;
    VkImageAspectFlags wdasp;
} P;
#include "lay.inc"

static const VkTexImage IMG = {7, 3, 1, 1};
static VkExec ex;
static VkExecTarget T = {7, &IMG, NULL, 0, 1, 64, 64};
static void put(int l, int n) { char b[8]; snprintf(b, sizeof b, "d%d", n); if (strlen(mem[l]) < 56) strcat(mem[l], b); }

// ops [a, b): digits set the layer, c / z clear it to 1 / 0, d draws, x copies. cur: the layer bound at a (-1 none)
static int record(const char *s, int a, int b, int cur) {
    for (int i = a; i < b; i++) {
        if (s[i] >= '0' && s[i] <= '2') cur = s[i] - '0';
        else if (s[i] == 'x') dc_drop("a copy");
        else if (cur < 0) continue;
        else if (s[i] == 'd') broken |= wiped[cur], put(cur, i), DC.pending &= DC.img == IMG.image ? ~(1u << cur) : ~0u;
        else {
            VkClearDepthStencilValue v = {s[i] == 'c', 0};
            T.base_layer = (uint32_t)cur;
            if (!dc_layered(&ex, &T, VK_IMAGE_ASPECT_DEPTH_BIT, &v)) strcpy(mem[cur], s[i] == 'c' ? "c" : "z");
            wiped[cur] = 0;
        }
    }
    return cur;
}

int main(int argc, char **argv) {
    const char *s = argv[1], *cuts = argv[2];   // a + in cuts: a chunk begins before that op
    int n = (int)strlen(s), again = 0;
    char start[3][64] = {"o", "o", "o"}, naive[3][64], whole[3][64];
    (void)argc;
    memcpy(mem, start, sizeof mem);
    for (int i = 0, cur = -1; i < n; i++) {   // the console
        if (s[i] >= '0' && s[i] <= '2') cur = s[i] - '0';
        else if (cur >= 0 && s[i] == 'd') put(cur, i);
        else if (cur >= 0 && s[i] != 'x') strcpy(mem[cur], s[i] == 'c' ? "c" : "z");
    }
    memcpy(naive, mem, sizeof mem), memcpy(mem, start, sizeof mem);
    record(s, 0, n, -1);
    memcpy(whole, mem, sizeof mem), memcpy(mem, start, sizeof mem);
    uint32_t whole_clears = all_clears;
    int kept = !broken && !wiped[0] && !wiped[1] && !wiped[2];

    int at[MAXC], curs[MAXC], k = 0, cur = -1;   // the walk
    VkExecLayers lay[MAXC], left = {0};
    at[k] = 0, curs[k] = -1, lay[k] = (VkExecLayers){0}, P.ch[0].dimg0 = 0, P.nch = ++k, P.wdrew = 1;
    for (int i = 0; i < n; i++) {
        if (i && cuts[i] == '+') at[k] = i, curs[k] = cur, lay[k] = P.lay, P.ch[k].dimg0 = P.ndimg, P.nch = ++k;
        if (s[i] == 'x' && lay_drops(OP_COPY_B2B)) P.lay.pending = 0;
        if (s[i] >= '0' && s[i] <= '2') {
            if (cur != s[i] - '0') P.wdrew = 0;
            cur = s[i] - '0', P.wdimg = 7, P.wdlayers = 3, P.wdbits = 1u << cur, P.wdasp = VK_IMAGE_ASPECT_DEPTH_BIT;
            if (!P.ndimg) P.dimg[P.ndimg++] = 7;
        } else if (cur >= 0 && s[i] == 'd') {
            P.wdrew = 1;
            if (P.lay.pending && P.wdimg == P.lay.img) P.lay.pending &= ~P.wdbits;
        } else if (cur >= 0 && s[i] != 'x') {
            p_clear_ds c = {s[i] == 'c', 1};
            lay_clear(&ex, &c);
        }
    }
    all_clears = 0;
    static const VkImage seen[1] = {7};
    for (int j = 0; j < k; j++) {   // the chunks, in order, each recorded again when it took too much for cleared
        int e = j + 1 < k ? at[j + 1] : n;
        char before[3][64];
        memcpy(before, mem, sizeof mem);
        uint32_t clears = all_clears;
        VkExecLayers now = {0};
        for (int pass = 0; pass < 2; pass++) {
            memset(&DC, 0, sizeof DC);
            DC.seen = seen, DC.nseen = P.ch[j].dimg0;
            if (lay[j].pending) DC.img = lay[j].img, DC.pending = lay[j].pending, DC.depth = lay[j].depth, DC.carried = 1;
            record(s, at[j], e, curs[j]);
            now = DC.pending ? (VkExecLayers){DC.img, DC.pending, DC.depth} : (VkExecLayers){0};
            if (pass || !lay[j].pending || !lay_trim(&lay[j], &left)) break;
            memcpy(mem, before, sizeof mem), all_clears = clears, again++;
        }
        left = now;
    }
    int bad = 0;
    for (int l = 0; l < 3 && kept; l++) bad += strcmp(whole[l], naive[l]) || strcmp(mem[l], naive[l]);
    printf("bad %d again %d clears %u whole %u kept %d\n", bad, again, all_clears, whole_clears, kept);
    if (bad) for (int l = 0; l < 3; l++) printf("layer %d: %s, console %s, uncut %s\n", l, mem[l], naive[l], whole[l]);
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {
        "dc.inc": srccut.between(INTERNAL, "typedef struct {   // MKW_DEPTH_CLEAR_ALL", "// Summed over the recording threads")
        + srccut.function(INTERNAL, "static inline int dc_seen("),
        "layered.inc": srccut.function(CLEAR, "static struct DcSeq *dc_seq(")
        + srccut.function(CLEAR, "static int dc_by_layer(")
        + srccut.function(CLEAR, "static int dc_layered("),
        "lay.inc": srccut.function(PAR, "static void lay_clear(")
        + srccut.function(PAR, "static int lay_trim(")
        + srccut.function(PAR, "static int lay_drops("),
    }
    return srccut.build(tmp_path_factory.mktemp("par_layers"), HARNESS, cuts, flags=("-std=gnu11", "-Wall"))


def may_cut(ops: str, i: int) -> bool:
    return i > 0 and (ops[i] in "012" or ops[i - 1] == "d")


def test_the_games_shadow_map_cut_anywhere(exe: Path) -> None:
    ops = "0cddd1cddd2cddd"
    places = [i for i in range(len(ops)) if may_cut(ops, i)]
    for cut in [*([i] for i in places), places]:
        out = srccut.run(exe, ops, "".join("+" if i in cut else " " for i in range(len(ops)))).stdout.strip()
        assert out == "bad 0 again 0 clears 1 whole 1 kept 1", f"cuts before ops {cut}: {out}"


def test_a_clear_to_another_depth_and_back(exe: Path) -> None:
    # layer 1 is cleared to 0 and to 1 again after the clear of every layer to 1: the last one was skipped. It must
    # not start a new sequence either: that would wipe what layer 0 holds
    for cuts in ("         ", "  +      ", "   +     "):
        out = srccut.run(exe, "0cd1zcd2c", cuts).stdout.strip()
        assert out.startswith("bad 0 ") and out.endswith("kept 1"), f"{cuts!r}: {out}"


def test_random_sequences_and_cuts(exe: Path) -> None:
    import random

    rng = random.Random(961)
    kept = again = 0
    for _ in range(2500):
        ops = ""
        for _ in range(rng.randint(1, 3)):  # a round over the layers in some order, now and then with one left out
            for layer in rng.sample("012", 3 if rng.random() < 0.95 else 2):
                ops += rng.choice(("", "", "x")) + layer + rng.choice(("c",) * 12 + ("z", "zc", "xc", ""))
                ops += "".join(rng.choice("dddx") for _ in range(rng.randint(0, 3)))
        cuts = "".join("+" if may_cut(ops, i) and rng.random() < 0.5 else " " for i in range(len(ops)))
        out = srccut.run(exe, ops, cuts).stdout.strip()
        assert out.startswith("bad 0 "), f"{ops!r} cut {cuts!r}: {out}"
        words = out.split("\n")[0].split()
        again += int(words[3])
        kept += int(words[9])
    print(f"sequences held to the console's {kept} of 2500, chunks recorded again {again}")
    assert kept > 800
