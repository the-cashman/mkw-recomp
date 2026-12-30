#!/usr/bin/env python3
"""The whole tuning of one machine in one unattended command: counting builds, races, profiles, tuned builds, checks.

Why: an update of the port or of Mesa changes code, and clang drops the counts of a changed function without a word (the
shipped 1.9.0 profile lost its busiest functions that way: tuned.py). Run it again after an update. Nothing in OUT changes
until everything is built and checked; any failure ends it with a non-zero code and the old files in place, and the next
attempt uses the races already run while the counting builds are the same.

Usage (python3's standard library; the builds run through --box, the driver's in radv.py's own container):
  python3 tools/build/retune.py OUT --exefs DIR --runner 'CMD {course} {mkw} {lib} {icd} {out}' [--box 'CMD ...']
      [--courses A,B,...] [--march znver3] [--jobs N] [--radv] [--keep-raw]
--runner plays one race: it starts {mkw} with the library {lib} and VK_DRIVER_FILES={icd} (empty without --radv) on {course}
    for 45 s or more with that driver's pipelines warm, lets the game end by itself, and leaves the *.profraw files of its
    working folder in {out}.
--box runs what needs clang, lld, ninja and uv, with this repository as its working folder (a container's command line).
OUT gets mkw, mkwgame.so, mkwgame.id, stamp.json and with --radv radv/ (radv.py's OUT). Hold one course out of --courses and race it
with the old and the new files: a gain on the trained courses alone is overfitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TUNED = ROOT / "build/tuned"
RADV = ROOT / "tools/build/radv.py"
COURSES = "Race_MooMooFarm_A_00,Race_Central_A_00,Race_Rainbow_A_00,Race_DinoDinoJungle_A_00,Race_SnowMountain_A_00"


class Failed(SystemExit):
    def __init__(self, why: str) -> None:
        super().__init__(f"retune: {why}; nothing was replaced")


def step(what: str, cmd: list[str]) -> str:
    t0 = time.monotonic()
    print(f"retune: {what} ...", flush=True)
    r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if r.returncode:
        print(r.stdout[-4000:])
        raise Failed(f"{what} failed ({r.returncode})")
    print(f"retune: {what}: {time.monotonic() - t0:.0f} s", flush=True)
    return r.stdout


def race(args: argparse.Namespace, course: str, icd: str) -> list[Path]:
    """One race's counts: of the runtime and the library (%m in their names, two numbers) and of the driver. Tried twice."""
    out = TUNED / "raw" / course
    train = TUNED / "train"
    names = {"course": course, "mkw": train / "mkw", "lib": train / "mkwgame.so", "icd": icd, "out": out}
    cmd = [part.format(**names) for part in shlex.split(args.runner)]

    def counts() -> list[Path]:
        raws = [p for p in out.glob("*.profraw") if p.stat().st_size]
        driver = [p for p in raws if p.name.startswith("radv-")]
        return raws if len(raws) - len(driver) >= 2 and (driver or not icd) else []

    if raws := (out / "done").exists() and counts():
        print(f"retune: race {course}: counts of these builds are there from a run before", flush=True)
        return raws
    for attempt in (1, 2):
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        print(f"retune: race {course} ({attempt}) ...", flush=True)
        rc = subprocess.run(cmd, check=False).returncode
        if rc == 0 and (raws := counts()):
            (out / "done").touch()
            return raws
        print(f"retune: {course}: rc {rc}, {len(list(out.glob('*.profraw')))} profiles", flush=True)
    raise Failed(f"no counts from two races on {course}")


def digest(*files: Path) -> str:
    h = hashlib.sha256()
    for p in files:
        h.update(p.read_bytes())
    return h.hexdigest()


def same_id(folder: Path) -> str:
    """The id the library and the runtime were built with; they must agree, or the game takes the library for old."""
    gid = (folder / "mkwgame.id").read_text().strip()
    for name in ("mkw", "mkwgame.so"):
        if gid.encode() not in (folder / name).read_bytes():
            raise Failed(f"{name} does not carry the id {gid}")
    return gid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--exefs", required=True, help="the game's exefs, as the box sees it")
    ap.add_argument("--runner", required=True)
    ap.add_argument("--box", default="")
    ap.add_argument("--courses", default=COURSES)
    ap.add_argument("--march", default="native")
    ap.add_argument("--gen", help="the generated C, as the box sees it (default: made from --exefs, 0.9 GB)")
    ap.add_argument(
        "--jobs", type=int, default=1, help="runners at a time; above 1 only when they queue the races themselves"
    )
    ap.add_argument(
        "--radv", action="store_true", help="a private driver too (31 %% fewer cycles in RADV, no frame gain)"
    )
    ap.add_argument("--keep-raw", action="store_true", help="the races' files stay in build/tuned/raw")
    args = ap.parse_args()
    out, box = args.out.expanduser().absolute(), shlex.split(args.box)
    tuned = [*box, "uv", "run", "tools/build/tuned.py"]
    common = ["--exefs", args.exefs, "--march", args.march, *(["--gen", args.gen] if args.gen else [])]
    icd = "" if not args.radv else str(TUNED / "train/radv/icd.json")

    step("counting runtime and library", [*tuned, "train", *common])
    if icd:
        step("counting driver", [sys.executable, str(RADV), "build", str(TUNED / "train/radv"), "--train", "--force",
                                 "--march", args.march])  # fmt: skip
    same_id(TUNED / "train")
    # the races of an attempt that failed later on are kept, and used again while the counting builds are the same
    raw = TUNED / "raw"
    key = digest(*(p for p in sorted((TUNED / "train").rglob("*")) if p.is_file()))
    if not (raw / "builds").is_file() or (raw / "builds").read_text() != key:
        shutil.rmtree(raw, ignore_errors=True)
        raw.mkdir(parents=True)
        (raw / "builds").write_text(key)
    with ThreadPoolExecutor(args.jobs) as pool:
        raws = [p for r in pool.map(lambda c: race(args, c, icd), args.courses.split(",")) for p in r]
    rel = [str(p.relative_to(ROOT)) for p in raws]
    ours = [p for p in rel if not Path(p).name.startswith("radv-")]
    step("tuned runtime and library", [*tuned, "build", *common, "--raw", *ours])
    gid = same_id(TUNED)
    new = out.with_name(out.name + ".new")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    if icd:
        profile = TUNED / "radv.profdata.zst"
        step("driver's profile", [*box, "python3", "tools/build/radv.py", "merge", str(profile.relative_to(ROOT)),
                                  *(p for p in rel if p not in ours)])  # fmt: skip
        step("tuned driver", [sys.executable, str(RADV), "build", str(new / "radv"), "--force", "--march", args.march,
                              "--profile", str(profile)])  # fmt: skip
    for name in ("mkw", "mkwgame.so", "mkwgame.id"):
        shutil.copy2(TUNED / name, new / name)
    commit = subprocess.run(["git", "describe", "--always", "--dirty", "--tags"], cwd=ROOT, capture_output=True, text=True,
                            check=False).stdout.strip()  # fmt: skip
    files = {p.name: digest(p) for p in (new / "mkw", new / "mkwgame.so")}
    stamp = {"commit": commit, "id": gid, "march": args.march, "courses": args.courses.split(","), "sha256": files}
    (new / "stamp.json").write_text(json.dumps(stamp, indent=1) + "\n")
    old = out.with_name(out.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    had = out.exists()
    if had:
        out.rename(old)  # kept: the way back
    new.rename(out)
    if not args.keep_raw:
        shutil.rmtree(raw)
    print(
        f"retune: {out}: {commit}, id {gid}, {len(raws)} profiles"
        + (f"; the files before it are in {old.name}" if had else "")
    )


if __name__ == "__main__":
    main()
