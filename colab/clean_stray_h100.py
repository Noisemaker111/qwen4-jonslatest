"""Colab-side cleanup helper for stray H100 GPTQ jobs (POSIX/Linux only)."""
import os
import pathlib
import signal
import subprocess
import sys


def _run_text(cmd, timeout=15):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return r.stdout or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return f"!! {exc}\n"


def main() -> int:
    if os.name == "nt" or not hasattr(os, "killpg"):
        print("clean_stray_h100.py is intended to run on a Colab Linux runtime, not Windows.", file=sys.stderr)
        return 1
    # Kill job_obl_h100_gptq.sh process group if running
    pidf = pathlib.Path("/content/h100_gptq.pid")
    if pidf.exists():
        try:
            pgid = int(pidf.read_text(encoding="utf-8", errors="replace").strip())
            os.killpg(pgid, signal.SIGKILL)
            print(f"Killed stray h100_gptq pgid={pgid}")
        except Exception as e:
            print(f"pgid kill note: {e}")
        pidf.unlink(missing_ok=True)
    # Remove stray Q8 download to free disk
    try:
        subprocess.run(["rm", "-rf", "/content/models/OBL_Q8", "/content/llama.cpp"], check=False, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"rm note: {exc}")
    print("=== DISK ===")
    print(_run_text(["df", "-h", "/content"], timeout=15))
    print("=== PS ===")
    print(_run_text(["ps", "aux"], timeout=15)[-1200:])
    print("=== POLY LOG ===")
    lp = pathlib.Path("/content/poly_e5_l4.log")
    print(lp.read_text(encoding="utf-8", errors="replace")[-1500:] if lp.exists() else "NO LOG")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
