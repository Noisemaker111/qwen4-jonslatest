"""One-command PolyStrata C++/CUDA configurator and incremental builder.

Eliminates repeated per-agent discovery of MSVC/SDK/CUDA/Ninja/CMake flags and
shares compiled C++/CUDA objects across git worktrees via sccache (when present)
while throttling `-j` cleanly when RAM is tight or another heavy job is active.

Examples:
  python tools/build_poly.py
  python tools/build_poly.py research/external/PolyStrata/.worktrees/opus-fast-load
  python tools/build_poly.py --target poly_basinkv_host_test --tests
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLY_ROOT = ROOT / "research" / "external" / "PolyStrata"
MSVC_VER = "14.44.35207"
SDK_VER = "10.0.26100.0"


def find_sccache() -> Path | None:
    found = shutil.which("sccache")
    if found:
        return Path(found)
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    candidates = [
        local_app / "Microsoft" / "WinGet" / "Links" / "sccache.exe",
        Path.home() / ".local" / "bin" / "sccache.exe",
    ]
    for p in candidates:
        if p.exists():
            return p
    pkgs = local_app / "Microsoft" / "WinGet" / "Packages"
    if pkgs.exists():
        for match in sorted(pkgs.glob("Mozilla.sccache*/*/sccache.exe")):
            return match
    return None


def find_tool(name: str) -> Path:
    found = shutil.which(name)
    if found:
        return Path(found)
    local_bin = Path.home() / ".local" / "bin" / f"{name}.exe"
    if local_bin.exists():
        return local_bin
    raise FileNotFoundError(f"Required build tool not found on PATH: {name}")


def sccache_basedirs(engine_src: Path) -> list[str]:
    """engine/ roots of every git worktree of the repo holding engine_src (plus engine_src), longest first."""
    engine_src = engine_src.resolve()
    roots = {str(engine_src)}
    try:
        out = subprocess.run(["git", "-C", str(engine_src), "worktree", "list", "--porcelain"], capture_output=True,
                             text=True, timeout=20).stdout
        for line in out.splitlines():
            if line.startswith("worktree "):
                eng = Path(line[len("worktree "):].strip()) / "engine"
                if eng.is_dir():
                    roots.add(str(eng.resolve()))
    except (OSError, subprocess.SubprocessError):
        pass
    return sorted(roots, key=lambda r: (-len(r), r.lower()))


def build_msvc_cuda_env(use_sccache: bool = True, base_dir: Path | None = None) -> tuple[dict[str, str], Path | None]:
    env = os.environ.copy()
    vc = ROOT / "tools" / "msvc" / "VC" / "Tools" / "MSVC" / MSVC_VER
    kit = ROOT / "tools" / "msvc" / "Windows Kits" / "10"
    cu = Path(os.environ.get("LOCALAPPDATA", "")) / "q4cuda" / "Library"

    for label, path in [("MSVC", vc), ("Windows SDK", kit), ("CUDA Toolkit", cu)]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {label} directory: {path}")

    inc_parts = [
        str(vc / "include"),
        str(kit / "Include" / SDK_VER / "ucrt"),
        str(kit / "Include" / SDK_VER / "um"),
        str(kit / "Include" / SDK_VER / "shared"),
        str(kit / "Include" / SDK_VER / "winrt"),
    ]
    lib_parts = [
        str(vc / "lib" / "x64"),
        str(kit / "Lib" / SDK_VER / "ucrt" / "x64"),
        str(kit / "Lib" / SDK_VER / "um" / "x64"),
    ]
    path_parts = [
        str(vc / "bin" / "Hostx64" / "x64"),
        str(kit / "bin" / SDK_VER / "x64"),
        str(cu / "bin"),
        str(Path.home() / ".local" / "bin"),
    ]
    sccache = find_sccache() if use_sccache else None
    if sccache is not None:
        path_parts.insert(0, str(sccache.parent))
        env.setdefault("SCCACHE_CACHE_SIZE", "25G")
        # The sccache server reads SCCACHE_BASEDIRS once, when it starts, so a server started for one tree never
        # strips another worktree's path and every worktree missed. Give it every worktree's engine/ root and run
        # one server per set of roots (port from the set): a new worktree gets a new server that knows it, and no
        # running build's server is restarted. All servers share one cache directory.
        dirs = sccache_basedirs(base_dir or (ROOT / "research" / "external" / "PolyStrata" / "engine"))
        env["SCCACHE_BASEDIRS"] = ";".join(dirs)
        # Preprocessor-cache ("direct") mode remembers an object's headers by path and, under SCCACHE_BASEDIRS, re-checks
        # the first tree's copies: a header changed in this tree but not in the tree that filled the entry still hit,
        # and the binary linked objects built against the old struct layout (strata-poly segfaulted at load, 2026-12-06).
        # Every compile is keyed by its preprocessed text instead.
        env["SCCACHE_DIRECT"] = "false"
        env["SCCACHE_SERVER_PORT"] = str(4300 + int(hashlib.sha256(("nodirect;" + env["SCCACHE_BASEDIRS"]).lower().encode()).hexdigest(), 16) % 600)

    env["INCLUDE"] = ";".join(inc_parts)
    env["LIB"] = ";".join(lib_parts)
    env["PATH"] = ";".join(path_parts) + ";" + env.get("PATH", "")
    env["CUDA_PATH"] = str(cu)
    return env, sccache


def recommend_jobs(explicit_jobs: int | None = None) -> int:
    if explicit_jobs is not None and explicit_jobs > 0:
        return explicit_jobs
    avail_gib = psutil.virtual_memory().available / (1024**3)
    heavy = 0
    for p in psutil.process_iter(["name"]):
        try:
            name = (p.info.get("name") or "").lower()
        except Exception:
            continue
        if name in ("llama-quantize.exe", "llama-perplexity.exe", "ninja.exe", "ptxas.exe", "cicc.exe"):
            heavy += 1
    cpu_cap = min(12, max(2, (os.cpu_count() or 8) // 2))
    ram_cap = max(2, int(avail_gib // 2.5))
    jobs = min(cpu_cap, ram_cap)
    if heavy >= 4:
        jobs = max(2, min(jobs, 4))
    elif heavy >= 1:
        jobs = max(2, min(jobs, 6))
    return jobs


def cmake_configure_args(
    engine_src: Path,
    build_dir: Path,
    env: dict[str, str],
    sccache: Path | None,
    build_tests: bool = False,
) -> list[str]:
    vc_bin = ROOT / "tools" / "msvc" / "VC" / "Tools" / "MSVC" / MSVC_VER / "bin" / "Hostx64" / "x64"
    cu_root = Path(env["CUDA_PATH"])
    args = [
        str(find_tool("cmake")),
        "-G",
        "Ninja",
        "-S",
        str(engine_src),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_C_COMPILER={str(vc_bin / 'cl.exe').replace(os.sep, '/')}",
        f"-DCMAKE_CXX_COMPILER={str(vc_bin / 'cl.exe').replace(os.sep, '/')}",
        f"-DCMAKE_CUDA_COMPILER={str(cu_root / 'bin' / 'nvcc.exe').replace(os.sep, '/')}",
        f"-DCUDAToolkit_ROOT={str(cu_root).replace(os.sep, '/')}",
        "-DCMAKE_CUDA_ARCHITECTURES=86",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_POLY=ON",
        "-DSTRATA_NATIVE_EXPERTS=ON",
        "-DSTRATA_OWN_CPU_QUANT=ON",
        "-DSTRATA_Q6K_EXPERTS=ON",
        "-DSTRATA_POLY_MMQ=OFF",
        f"-DSTRATA_BUILD_TESTS={'ON' if build_tests else 'OFF'}",
    ]
    if sccache is not None:
        sc = str(sccache).replace(os.sep, "/")
        args += [
            f"-DCMAKE_C_COMPILER_LAUNCHER={sc}",
            f"-DCMAKE_CXX_COMPILER_LAUNCHER={sc}",
            f"-DCMAKE_CUDA_COMPILER_LAUNCHER={sc}",
            # Embedded debug info (/Z7) lets sccache cache MSVC objects instead of rejecting /Zi shared PDBs.
            "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded",
            "-DCMAKE_CXX_FLAGS_RELEASE=/O2 /Ob2 /DNDEBUG /Z7",
        ]
    else:
        args.append("-DGGML_CCACHE=OFF")
    return args


CUDA_RUNTIME_DLLS = ("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll")


def copy_cuda_runtime(cu_bin: Path, out_dir: Path) -> list[str]:
    """The exe imports cudart and cublas (which loads cublasLt) and is started by the gateway with only a CUDA 13
    PATH, so the CUDA 12 runtime it was built against has to sit beside it; a fresh build dir would not start."""
    names = []
    for pattern in CUDA_RUNTIME_DLLS:
        for src in cu_bin.glob(pattern):
            dst = out_dir / src.name
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
            names.append(src.name)
    return sorted(names)


def resolve_engine_src(repo_or_engine: Path) -> Path:
    p = repo_or_engine.resolve()
    if (p / "CMakeLists.txt").exists():
        return p
    if (p / "engine" / "CMakeLists.txt").exists():
        return p / "engine"
    raise FileNotFoundError(f"Could not find PolyStrata engine CMakeLists.txt under {p}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast one-command PolyStrata C++/CUDA builder.")
    parser.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_POLY_ROOT),
        help="PolyStrata checkout/worktree root or engine/ dir (default: main checkout)",
    )
    parser.add_argument("--build-dir", default=None, help="Override build directory (default: <engine>/build)")
    parser.add_argument("--target", default="strata-poly", help="CMake/Ninja target (default: strata-poly)")
    parser.add_argument("--tests", action="store_true", help="Enable STRATA_BUILD_TESTS=ON")
    parser.add_argument("--jobs", "-j", type=int, default=None, help="Explicit Ninja -j concurrency")
    parser.add_argument("--reconfigure", action="store_true", help="Force CMake reconfigure even if build.ninja exists")
    parser.add_argument("--no-sccache", action="store_true", help="Disable sccache compiler launcher")
    parser.add_argument("--configure-only", action="store_true", help="Only run CMake configure, do not compile")
    parser.add_argument("--json", action="store_true", help="Print structured JSON summary at end")
    args = parser.parse_args()

    engine_src = resolve_engine_src(Path(args.path))
    build_dir = Path(args.build_dir).resolve() if args.build_dir else (engine_src / "build")
    env, sccache = build_msvc_cuda_env(use_sccache=not args.no_sccache, base_dir=engine_src)
    jobs = recommend_jobs(args.jobs)

    t0 = time.perf_counter()
    configured = False
    # --tests on a build dir configured without them has no test targets ("unknown target"): configure it again
    cache = build_dir / "CMakeCache.txt"
    tests_off = args.tests and cache.exists() and "STRATA_BUILD_TESTS:BOOL=ON" not in cache.read_text(errors="replace")
    if args.reconfigure or tests_off or not (build_dir / "build.ninja").exists():
        cfg_cmd = cmake_configure_args(engine_src, build_dir, env, sccache, build_tests=args.tests)
        print(f"[build_poly] configuring {build_dir} (sccache={'on' if sccache else 'off'}, tests={'on' if args.tests else 'off'})", flush=True)
        res = subprocess.run(cfg_cmd, env=env)
        if res.returncode != 0:
            return res.returncode
        configured = True

    t_cfg = time.perf_counter() - t0
    if not args.configure_only:
        ninja = find_tool("ninja")
        build_cmd = [str(ninja), "-C", str(build_dir), "-j", str(jobs), args.target]
        print(f"[build_poly] building target={args.target} with -j {jobs} (free RAM {psutil.virtual_memory().available / (1024**3):.1f} GiB)", flush=True)
        res = subprocess.run(build_cmd, env=env)
        if res.returncode != 0:
            return res.returncode
        if not copy_cuda_runtime(Path(env["CUDA_PATH"]) / "bin", build_dir):
            print(f"[build_poly] no CUDA runtime DLLs in {env['CUDA_PATH']}\\bin; the exe needs them beside it", flush=True)
            return 1

    total_s = time.perf_counter() - t0
    exe = build_dir / f"{args.target}.exe"
    summary = {
        "ok": True,
        "engine_src": str(engine_src),
        "build_dir": str(build_dir),
        "target": args.target,
        "binary": str(exe) if exe.exists() else None,
        "sccache": str(sccache) if sccache else None,
        "jobs": jobs,
        "configured": configured,
        "configure_s": round(t_cfg, 2),
        "total_s": round(total_s, 2),
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"[build_poly] done in {total_s:.2f}s -> {summary['binary'] or build_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
