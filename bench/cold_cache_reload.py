"""Puts the live gateway in the state an ARK test or a RAM bench leaves it in: the model parked on a tenant and its files
out of Windows' file cache. Inside its rtx3070 lease it stops the gateway's engine (POST /admin/stop: the gateway parks
on this lease) and drops both model shards from the cache (bench/cold_start.py's unbuffered open); when the lease ends
the gateway reloads by itself. Pair it with bench/live_reload_watch.py to time the first chat after that reload.

  compute run --need rtx3070 -- python bench/cold_cache_reload.py"""
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools"))
import psutil  # noqa: E402
from cold_start import drop_from_file_cache  # noqa: E402
from engine_proc import require_rtx3070  # noqa: E402
import latest_engine  # noqa: E402

GW = "http://127.0.0.1:11435"


def main():
    require_rtx3070("cold_cache_reload")
    req = urllib.request.Request(f"{GW}/admin/stop", data=json.dumps({"force": True}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        print("gateway:", r.read().decode())
    for p in psutil.process_iter(["name"]):   # the engine's exit: nothing may map the files when they are dropped
        if (p.info["name"] or "").lower().startswith("strata-poly"):
            try:
                p.wait(60)
            except psutil.Error:
                pass
    model = Path(latest_engine.flag_value(latest_engine.config()["args"], "--model"))
    for shard in sorted(model.parent.glob(model.name.replace("00001-of", "*-of"))):
        drop_from_file_cache(shard.resolve())
        print("dropped from the file cache:", shard.name)
    with urllib.request.urlopen(f"{GW}/admin/status", timeout=5) as r:
        card = json.loads(r.read())["card"]
    print("card:", card["state"], card.get("holder"), time.strftime("%I:%M:%S %p"))


if __name__ == "__main__":
    main()
