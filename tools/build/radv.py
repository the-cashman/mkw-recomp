#!/usr/bin/env python3
"""A private build of the installed RADV (Mesa's Vulkan driver for AMD), compiled with a profile of this game's races.

Why: RADV is a third of the CPU of the threads that record a race's draws, and distributions build Mesa for every x86-64
CPU and without a profile. The source is that of the installed package, its distribution's patches included, from the
package's own repository and with its signature checked; only the compiler and its flags differ. Nothing of the system is
replaced: the game is started with VK_DRIVER_FILES=OUT/icd.json, and only while OUT was built from the very version that
is installed (check). It has a build id of its own, so its pipelines never mix with the system driver's: the first start
after a build warms them again.

Usage (Fedora and its relatives with podman; no root, python3's standard library only):
  python3 tools/build/radv.py build OUT      # does nothing when OUT is of the installed version and loads; else builds it
                                             # in a container (the first time ~2 min for its image, then ~1 min) and
                                             # replaces OUT whole at the end. Fails without touching OUT: safe unattended
  python3 tools/build/radv.py check OUT      # exit 0: of the installed version, and it loads
  python3 tools/build/radv.py env OUT        # prints VK_DRIVER_FILES=OUT/icd.json, or nothing (then: the system's), for a
                                             # launcher: env $(python3 radv.py env OUT) mkw --play
The profile is tools/pgo/radv.profdata.zst (--profile). A Mesa with other code only loses the counts of the functions that
changed. To train it again:
  python3 tools/build/radv.py build OUT --train          # a counting driver; each run of the game with it leaves
                                                         # radv-<pid>.profraw in the game's working folder
  python3 tools/build/radv.py merge PROFILE.zst RAW...   # the runs' files into a profile
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

PACKAGE = "mesa-vulkan-drivers.x86_64"
KEYS = Path("/etc/pki/rpm-gpg")
ICD = Path("/usr/share/vulkan/icd.d/radeon_icd.x86_64.json")
PROFILE = Path(__file__).resolve().parent.parent / "pgo/radv.profdata.zst"
LIB = "libvulkan_radeon.so"
# Where a vendor's source packages are and which of the system's keys signs them ({f}: Fedora's release)
SOURCES = {
    "Terra": ("https://repos.fyralabs.com/terra{f}-mesa-source", "RPM-GPG-KEY-terra{f}-mesa-source"),
    "Fedora Project": ("", "RPM-GPG-KEY-fedora-{f}-x86_64"),   # the container's own repositories
}  # fmt: skip
TOOLS = """bison clang compiler-rt elfutils-libelf-devel expat-devel flex glslang gcc-c++ libX11-devel libXrandr-devel
libdisplay-info-devel libdrm-devel libxcb-devel libxshmfence-devel libzstd-devel lld llvm meson ninja-build patch python3-mako
python3-packaging python3-pyyaml rpm-build spirv-tools-devel systemd-devel wayland-devel wayland-protocols-devel
xcb-util-keysyms-devel xz zlib-devel""".split()
# The package's own options (mesa.spec) with every other driver and API left out. No LTO: Mesa's meson.build refuses it.
OPTIONS = """--buildtype=plain -Db_ndebug=true -Dplatforms=x11,wayland -Dgallium-drivers= -Dvulkan-drivers=amd -Dvulkan-layers=
-Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dllvm=enabled -Dshared-llvm=enabled
-Dvalgrind=disabled -Dbuild-tests=false -Dlibunwind=disabled -Dspirv-tools=enabled -Dgallium-va=disabled -Dgallium-rusticl=false
-Dvideo-codecs=all""".split()


def out(*cmd: str) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode:
        raise SystemExit(f"radv: {' '.join(cmd[:4])} failed: {(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout.strip()


def installed() -> dict[str, str]:
    fmt = "%{VERSION}-%{RELEASE}\t%{VENDOR}\n"
    mesa, vendor = out("rpm", "-q", "--qf", fmt, PACKAGE).splitlines()[0].split("\t")
    llvm = out("rpm", "-q", "--qf", "%{VERSION}\n", "llvm-libs.x86_64").splitlines()[0]
    return {"mesa": mesa, "vendor": vendor, "llvm": llvm}


def usable(folder: Path) -> str:
    """Why the driver in folder is not to be used, "" when it is."""
    try:
        stamp = json.loads((folder / "stamp.json").read_text())
    except OSError, ValueError:
        return "none built"
    now = installed()
    if any(stamp.get(k) != now[k] for k in ("mesa", "vendor")):
        return f"built from {stamp.get('mesa')} ({stamp.get('vendor')}), installed is {now['mesa']} ({now['vendor']})"
    try:  # it needs the system's libLLVM of the version it was linked with, among others
        ctypes.CDLL(str(folder / LIB)).vk_icdGetInstanceProcAddr
    except (OSError, AttributeError) as e:
        return f"does not load: {e}"
    return ""


def differs(folder: Path) -> str:
    """What the driver in folder reports otherwise than the system's (extensions, features, limits), "" when nothing: a
    source or an option that is not the installed driver's shows here. Not checked without vulkaninfo."""
    if not shutil.which("vulkaninfo"):
        return ""
    said = []
    for icd in (folder / "icd.json", ICD):
        r = subprocess.run(["vulkaninfo"], env=os.environ | {"VK_DRIVER_FILES": str(icd)}, capture_output=True,
                           text=True, check=False, timeout=60)  # fmt: skip
        said.append([ln for ln in r.stdout.splitlines() if not re.search(r"UUID|[Bb]udget|[Uu]sage", ln)])
    if len(said[1]) < 100:
        return ""  # no GPU to ask here
    return next((f"{a.strip()!r}, the system's says {b.strip()!r}" for a, b in zip(*said, strict=False) if a != b),
                "" if len(said[0]) == len(said[1]) else "more or fewer lines")  # fmt: skip


def whole(raw: bytes) -> bytes:
    """A raw profile of clang's continuous mode (the game leaves by _exit, so the counts live in the mapped file) ends
    after the names, where llvm-profdata expects a value profile of each function with value sites ("truncated profile
    data"): an empty one each. Raw version 11 (LLVM 23): 19 header words, records of 72 bytes."""
    head = struct.unpack_from("<19Q", raw)
    if head[0] != 0xFF6C70726F667281 or head[1] & 0xFF != 11:
        raise SystemExit("radv: not a raw profile of LLVM 23, whose layout is the one known here")
    at, records = 19 * 8 + head[2], head[3]
    sites = sum(any(struct.unpack_from("<3H", raw, at + 72 * i + 60)) for i in range(records))
    return raw + struct.pack("<II", 8, 0) * sites


def container(engine: str, now: dict[str, str], release: str, work: Path, *args: str) -> None:
    """This script again, in a container with the build tools and the system's own LLVM version."""
    tag = f"mkw-radv:{release}-{now['llvm']}"
    if subprocess.run([engine, "image", "inspect", tag], capture_output=True, check=False).returncode:
        text = (f"FROM registry.fedoraproject.org/fedora:{release}\n"
                f"RUN dnf -y -q install {' '.join(TOOLS)} llvm-devel-{now['llvm']} && dnf clean all\n")  # fmt: skip
        (work / "Containerfile").write_text(text)
        subprocess.run([engine, "build", "-q", "-t", tag, "-f", str(work / "Containerfile"), str(work)], check=True)
    keys = ["-v", f"{KEYS}:/keys:ro"] if KEYS.is_dir() else []
    subprocess.run(["nice", engine, "run", "--rm", "--security-opt", "label=disable", "-v", f"{work}:/work", *keys,
                    "-v", f"{Path(__file__).resolve()}:/radv.py:ro", "-w", "/work", tag, "python3", "/radv.py", "inside",
                    *args], check=True)  # fmt: skip


def source(now: dict[str, str], release: str) -> Path:
    """In the container: the installed package's source, its signature checked, unpacked and patched."""
    if now["vendor"] not in SOURCES:
        raise SystemExit(f"radv: no source repository known for packages of {now['vendor']!r} (SOURCES)")
    url, key = (s.format(f=release) for s in SOURCES[now["vendor"]])
    repo = [f"--repofrompath=src,{url}", "--repo=src", "--no-gpgchecks"] if url else []  # checked right below instead
    out("dnf", "-q", *repo, "download", "--srpm", f"mesa-{now['mesa']}")
    rpms = list(Path().glob("mesa-*.src.rpm"))
    if len(rpms) != 1:
        raise SystemExit(f"radv: mesa-{now['mesa']}'s source package is not (or no longer) in its repository")
    out("rpmkeys", "--dbpath", "/tmp/keys", "--import", f"/keys/{key}")
    signed = out("rpmkeys", "--dbpath", "/tmp/keys", "--checksig", str(rpms[0]))
    got = out("rpm", "-qp", "--nosignature", "--qf", "%{VERSION}-%{RELEASE}\t%{VENDOR}", str(rpms[0]))
    if not signed.endswith("signatures OK") or got != f"{now['mesa']}\t{now['vendor']}":
        raise SystemExit(f"radv: the source package is not the installed one's, or not signed by {key}: {signed} {got}")
    print(f"radv: source {rpms[0].name}: {signed.partition(': ')[2]} ({key})", flush=True)
    pkg = Path("pkg")
    pkg.mkdir()
    subprocess.run(f"rpm2archive -n '{rpms[0]}' | tar -x -C pkg", shell=True, check=True)
    spec = out("rpmspec", "-P", "--define", f"_sourcedir {pkg.resolve()}", str(next(pkg.glob("*.spec"))))
    out("tar", "-xf", str(next(pkg.glob("mesa-*.tar.*"))))
    src = next(p for p in Path().glob("mesa-*") if p.is_dir())
    for name in re.findall(r"(?m)^Patch\d*:\s*(\S+)", spec):
        patch = (pkg / name.rsplit("/", 1)[-1]).resolve()
        out("patch", "-p1", "--fuzz=0", "-s", "-d", str(src), "-i", str(patch))
        print(f"radv: patch {patch.name}", flush=True)
    return src


def inside(args: argparse.Namespace) -> None:
    now = json.loads(Path("now.json").read_text())
    src = source(now, args.release)
    flags = f"-O2 -march={args.march}"
    if args.train:
        flags += (" -fprofile-generate -mllvm -runtime-counter-relocation"
                  " -Xclang -fprofile-instrument-path=radv-%p%c.profraw")  # fmt: skip
    elif Path("profile.zst").is_file():
        from compression import zstd  # Python 3.14

        Path("radv.profdata").write_bytes(zstd.decompress(Path("profile.zst").read_bytes()))
        flags += (" -ffunction-sections -fsplit-machine-functions -mllvm -enable-ext-tsp-block-placement"
                  " -fprofile-use=/work/radv.profdata -Wno-profile-instr-out-of-date -Wno-profile-instr-unprofiled"
                  " -Wno-backend-plugin")  # fmt: skip
    env = os.environ | {"CC": "clang", "CXX": "clang++", "CC_LD": "lld", "CXX_LD": "lld", "CFLAGS": flags,
                        "CXXFLAGS": flags, "LDFLAGS": "-fprofile-generate" if args.train else ""}  # fmt: skip
    for cmd in (["meson", "setup", "obj", str(src), *OPTIONS], ["ninja", "-C", "obj", f"src/amd/vulkan/{LIB}"]):
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if r.returncode:
            raise SystemExit(f"radv: {cmd[0]} failed:\n{(r.stdout + r.stderr)[-3000:]}")
    shutil.copy2(f"obj/src/amd/vulkan/{LIB}", LIB)


def build(args: argparse.Namespace) -> None:
    now, folder = installed(), args.out.expanduser().absolute()
    why = usable(folder)
    if not why and not args.train and not args.force:
        print(f"radv: {folder} is of the installed {now['mesa']} and loads: nothing to do")
        return
    print(f"radv: {why or 'asked for'}: building {now['mesa']} ({now['vendor']})", flush=True)
    release = out("rpm", "-E", "%fedora")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".radv-", dir=folder.parent) as tmp:
        work = Path(tmp)
        (work / "now.json").write_text(json.dumps(now))
        if args.profile.is_file() and not args.train:
            shutil.copy2(args.profile, work / "profile.zst")
        extra = ["--train"] if args.train else []
        container(args.engine, now, release, work, "--march", args.march, "--release", release, *extra)
        new = work / "new"
        new.mkdir()
        shutil.copy2(work / LIB, new)
        icd = json.loads(ICD.read_text())
        icd["ICD"]["library_path"] = f"./{LIB}"  # beside the manifest
        (new / "icd.json").write_text(json.dumps(icd, indent=1) + "\n")
        prof = "counting" if args.train else hashlib.sha256((work / "profile.zst").read_bytes()).hexdigest()[:16] \
            if (work / "profile.zst").is_file() else "none"  # fmt: skip
        (new / "stamp.json").write_text(json.dumps(now | {"march": args.march, "profile": prof}, indent=1) + "\n")
        if why := usable(new) or differs(new):
            raise SystemExit(f"radv: the new driver is not usable, the old stays: {why}")
        old = work / "old"
        if folder.exists():
            folder.rename(old)
        new.rename(folder)
    print(f"radv: {folder}: {LIB} {(folder / LIB).stat().st_size >> 20} MiB, profile {prof}")


def merge(args: argparse.Namespace) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for i, r in enumerate(args.raw):
            files.append(Path(tmp) / f"{i}.profraw")
            files[-1].write_bytes(whole(r.read_bytes()))
        out("llvm-profdata", "merge", "--sparse", "-o", f"{tmp}/radv.profdata", *map(str, files))
        from compression import zstd  # Python 3.14

        args.out.write_bytes(zstd.compress((Path(tmp) / "radv.profdata").read_bytes(), 19))
    print(f"radv: {args.out}: {args.out.stat().st_size >> 10} KiB of {len(args.raw)} runs")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="what", required=True)
    b = sub.add_parser("build", help="the driver of the installed version into OUT, if it is not there yet")
    b.add_argument("out", type=Path)
    b.add_argument("--force", action="store_true", help="build it even so")
    b.add_argument("--train", action="store_true", help="a driver that counts, for a new profile")
    b.add_argument("--profile", type=Path, default=PROFILE)
    b.add_argument("--march", default="native")
    b.add_argument("--engine", default="podman")
    for name, text in (("check", "exit 0 when OUT is to be used"), ("env", "the launcher's variable, or nothing")):
        sub.add_parser(name, help=text).add_argument("out", type=Path)
    m = sub.add_parser("merge", help="training runs into a profile (llvm-profdata of LLVM 23)")
    m.add_argument("out", type=Path)
    m.add_argument("raw", type=Path, nargs="+")
    i = sub.add_parser("inside")  # what build runs in the container
    i.add_argument("--march")
    i.add_argument("--release")
    i.add_argument("--train", action="store_true")
    args = ap.parse_args()
    if args.what in ("check", "env"):
        folder = args.out.expanduser().absolute()
        why = usable(folder)
        if args.what == "env":
            print("" if why else f"VK_DRIVER_FILES={folder / 'icd.json'}", end="" if why else "\n")
            if why:
                print(f"radv: the system's driver: {why}", file=sys.stderr)
            return
        print(f"radv: {why or 'usable'}")
        sys.exit(1 if why else 0)
    {"build": build, "merge": merge, "inside": inside}[args.what](args)


if __name__ == "__main__":
    main()
