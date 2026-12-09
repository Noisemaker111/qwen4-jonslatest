"""Score the model `qwen4-jonslatest` points to against OBLITERATED-Q8_0 on the pinned 32-chunk KLD corpus (GPU, ~2 min)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import build_dp_quants as dq
from engine_proc import rtx3070_lease

def latest_model() -> tuple[str, Path]:
    cps = json.loads((ROOT / "tools/qwen4-gateway/checkpoints.json").read_text(encoding="utf-8"))
    items = cps if isinstance(cps, list) else cps.get("checkpoints", list(cps.values()) if isinstance(cps, dict) else [])
    for c in items:
        if isinstance(c, dict) and c.get("latest"):
            m = c.get("model") or c.get("model_path")
            return c.get("id", "?"), (ROOT / m) if m and not Path(m).is_absolute() else Path(m)
    raise SystemExit("no checkpoint marked latest in checkpoints.json")

def main() -> int:
    cid, model = latest_model()
    if dq.sha256_file(dq.KLD_CORPUS) != dq.EXPECTED_KLD_CORPUS_SHA256:
        raise SystemExit("KLD corpus SHA mismatch")
    log = dq.LOGS_DIR / f"kld_{cid}_local.log"
    with rtx3070_lease(f"score_latest:{cid}"):
        text, secs, backend = dq.run_perplexity_cmd(model, ["--kl-divergence-base", str(dq.Q8_BASE_KLD), "--kl-divergence"], log, device="gpu")
    r = dq.parse_kld_log(text)
    out = {"checkpoint": cid, "model": str(model), "elapsed_s": secs, "backend": backend, "log": str(log), **r}
    print(json.dumps(out, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
