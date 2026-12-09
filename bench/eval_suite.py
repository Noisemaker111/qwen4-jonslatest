"""
Deterministic speed + public benchmark evaluator (HumanEval + GSM8K)
for any OpenAI-compatible local inference server.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

SANDBOX_MISSING_REASON = "no OS-enforced disposable network-disabled HumanEval sandbox available"
UNSAFE_LOCAL_REASON = "unsafe local HumanEval execution (v2-unsafe-local) is not promotion-eligible"
SCORER_VERSION_SANDBOX = "v2-os-sandbox"
SCORER_VERSION_UNSAFE_LOCAL = "v2-unsafe-local"
SCORER_VERSION = SCORER_VERSION_SANDBOX
DEFAULT_SANDBOX_IMAGE = os.environ.get("Q4_HE_SANDBOX_IMAGE", "python:3.12-slim")
DEFAULT_SAMPLE_DATASETS = "./bench/datasets.json"
DEFAULT_FULL_DATASETS = "./bench/datasets_full.json"
FULL_HE_COUNT = 164
FULL_GSM_COUNT = 300
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
_GGUF_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_INVALID_IDENTITY_TOKENS = frozenset({"", "unknown", "unspecified", "none", "null"})


class SandboxUnavailableError(RuntimeError):
    """Raised when HumanEval scoring is requested without an OS-enforced sandbox."""


def _stream_sha256(path: str, chunk_size: int = 1024 * 1024) -> str:
    """Stream full-file SHA-256 in 1 MiB chunks without skipping any bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _try_verified_package_sha256(path: str, expected_size: int) -> str | None:
    """Accept a verified .package.json sidecar sha256 ONLY after verifying file size matches."""
    if not path.lower().endswith(".gguf"):
        return None
    base_name = os.path.basename(path)
    candidates: list[tuple[str, str]] = [(f"{path}.package.json", "direct")]
    m = _GGUF_SHARD_RE.match(path)
    if m and int(m.group(2)) != 1:
        shard1 = f"{m.group(1)}-00001-of-{m.group(3)}.gguf"
        candidates.append((f"{shard1}.package.json", "shard2"))

    for manifest_path, kind in candidates:
        if not os.path.isfile(manifest_path):
            continue
        try:
            with open(manifest_path, encoding="utf-8") as mf:
                manifest = json.load(mf)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(manifest, dict):
            continue

        entries: list[tuple[dict, bool]] = []
        if kind == "direct":
            if isinstance(manifest.get("shard1"), dict):
                checks = manifest.get("checks") if isinstance(manifest.get("checks"), dict) else {}
                ok = bool(manifest.get("shard1_transfer_ready") or checks.get("sha256_computed"))
                entries.append((manifest["shard1"], ok))
            if "sha256" in manifest and "bytes" in manifest:
                entries.append((manifest, bool(manifest.get("verified", True))))
        else:
            ple = manifest.get("ple") if isinstance(manifest.get("ple"), dict) else {}
            shard2 = ple.get("shard2") if isinstance(ple.get("shard2"), dict) else None
            if shard2 is not None:
                entries.append((shard2, bool(shard2.get("verified"))))

        for entry, verified in entries:
            if not verified:
                continue
            entry_bytes = entry.get("bytes")
            entry_sha = entry.get("sha256")
            entry_name = entry.get("filename")
            if entry_name and entry_name != base_name:
                continue
            if (
                isinstance(entry_bytes, int)
                and not isinstance(entry_bytes, bool)
                and entry_bytes == expected_size
                and isinstance(entry_sha, str)
                and _SHA256_RE.match(entry_sha)
            ):
                return entry_sha.lower()
    return None


def compute_file_sig(path: str | os.PathLike | None, label: str = "file") -> str:
    """Compute a full-content SHA-256 signature for a file or directory directly from disk bytes.

    Never trusts sidecar .package.json manifests by size/mtime alone so a stale or tampered
    manifest cannot mask modified artifact bytes.
    """
    if not path:
        return f"{label}:unknown"
    p = os.fspath(path)
    if os.path.isfile(p):
        digest = _stream_sha256(p)
        return f"{label}:{digest}"
    if os.path.isdir(p):
        h = hashlib.sha256()
        file_count = 0
        for dirpath, dirnames, filenames in os.walk(p):
            dirnames.sort()
            for fn in sorted(filenames):
                fp = os.path.join(dirpath, fn)
                rel = os.path.relpath(fp, p).replace("\\", "/")
                h.update(f"{rel}:{_stream_sha256(fp)}\n".encode("utf-8"))
                file_count += 1
        if file_count == 0:
            return f"{label}:unknown"
        return f"{label}:{h.hexdigest()}"
    return f"{label}:unknown"


def discover_gguf_shards(model_path: str | os.PathLike | None) -> list[str]:
    """Return every GGUF shard in order (-00001-of-0000N .. -0000N-of-0000N), or [] if any is missing."""
    if not model_path:
        return []
    p = os.fspath(model_path)
    m = _GGUF_SHARD_RE.match(p)
    if not m:
        return [p] if os.path.isfile(p) else []
    prefix, _idx_str, count_str = m.groups()
    count = int(count_str)
    if count <= 0:
        return []
    shards = [f"{prefix}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
    if not all(os.path.isfile(s) for s in shards):
        return []
    return shards


def compute_model_sig(model_path: str | os.PathLike | None) -> str:
    """Hash every loaded GGUF shard for a model (returns 'model:unknown' if any shard is missing)."""
    shards = discover_gguf_shards(model_path)
    if not shards:
        return "model:unknown"
    if len(shards) == 1:
        return compute_file_sig(shards[0], "model")
    h = hashlib.sha256()
    for shard in shards:
        shard_sig = compute_file_sig(shard, "shard")
        if not is_valid_identity_value(shard_sig):
            return "model:unknown"
        h.update(f"{os.path.basename(shard)}:{shard_sig}\n".encode("utf-8"))
    return f"model:{h.hexdigest()}"


def compute_dataset_sig(datasets_path: str | os.PathLike) -> str:
    return f"dataset:{_stream_sha256(os.fspath(datasets_path))[:16]}"


def compute_task_content_sha256(suite: str, item: dict) -> str:
    """Compute a stable SHA-256 over a single task's prompt/test (HE) or question/answer (GSM8K)."""
    if suite == "humaneval":
        payload = {
            "suite": "humaneval",
            "task_id": str(item.get("task_id") or item.get("id") or ""),
            "prompt": str(item.get("prompt", "")),
            "test": str(item.get("test", "")),
            "entry_point": str(item.get("entry_point", "")),
        }
    elif suite == "gsm8k":
        payload = {
            "suite": "gsm8k",
            "task_id": str(item.get("task_id") or item.get("id") or ""),
            "question": str(item.get("question", "")),
            "answer": str(item.get("answer", "")),
        }
    else:
        payload = {"suite": suite, "item": item}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_valid_identity_value(value) -> bool:
    """Return True iff value is a concrete, non-empty, non-unknown identity field."""
    if not isinstance(value, str):
        return False
    s = value.strip()
    if not s or s.lower() in _INVALID_IDENTITY_TOKENS:
        return False
    if ":" in s:
        _, suffix = s.split(":", 1)
        if suffix.strip().lower() in _INVALID_IDENTITY_TOKENS:
            return False
    return True


def is_reusable_identity(
    model_sig,
    binary_sig,
    template_sig,
    mode,
    max_tokens,
    task_id,
    task_content_sha256,
    scorer_version,
) -> bool:
    """Refuse task reuse whenever ANY identity field is missing or 'unknown'."""
    return (
        all(
            is_valid_identity_value(v)
            for v in (model_sig, binary_sig, template_sig, mode, task_id, task_content_sha256, scorer_version)
        )
        and isinstance(max_tokens, int)
        and not isinstance(max_tokens, bool)
        and max_tokens > 0
    )


def resolve_datasets_path(datasets_arg: str | os.PathLike | None, full: bool) -> str:
    """Select datasets_full.json when full=True, or datasets.json for sample runs."""
    raw = os.fspath(datasets_arg) if datasets_arg else ""
    if full:
        if not raw:
            return DEFAULT_FULL_DATASETS
        if os.path.basename(raw) == "datasets.json":
            return os.path.join(os.path.dirname(raw), "datasets_full.json")
        return raw
    return raw or DEFAULT_SAMPLE_DATASETS


def compute_checkpoint_sigs(checkpoint: dict | None, root: str | os.PathLike | None = None) -> tuple[str, str, str]:
    """Derive immutable (model_sig, binary_sig, template_sig) from a gateway checkpoint entry."""
    if not isinstance(checkpoint, dict):
        return "model:unknown", "binary:unknown", "template:unknown"
    base = os.fspath(root) if root else ""

    def _resolve(rel: str | None) -> str:
        if not rel:
            return ""
        return rel if os.path.isabs(rel) or not base else os.path.join(base, rel)

    cfg_path = _resolve(checkpoint.get("config"))
    cfg_data: dict | None = None
    if cfg_path:
        if not os.path.isfile(cfg_path):
            cfg_data = None
        else:
            try:
                with open(cfg_path, encoding="utf-8") as cf:
                    parsed = json.load(cf)
                if isinstance(parsed, dict):
                    cfg_data = parsed
            except (OSError, json.JSONDecodeError):
                cfg_data = None

    model_path = _resolve(checkpoint.get("model"))
    if not model_path and isinstance(cfg_data, dict):
        cfg_args = cfg_data.get("args") or []
        for idx, arg in enumerate(cfg_args):
            if arg == "--model" and idx + 1 < len(cfg_args):
                model_path = _resolve(cfg_args[idx + 1])
                break
    binary_path = _resolve(checkpoint.get("binary"))
    if not binary_path and isinstance(cfg_data, dict):
        binary_path = _resolve(cfg_data.get("exe"))

    model_sig = compute_model_sig(model_path)
    binary_sig = compute_file_sig(binary_path, "binary")

    th = hashlib.sha256()
    template_missing = False
    if cfg_path:
        cfg_sig = compute_file_sig(cfg_path, "config")
        if not is_valid_identity_value(cfg_sig):
            template_missing = True
        else:
            th.update(f"config:{cfg_sig}\n".encode("utf-8"))

    if isinstance(cfg_data, dict) and cfg_data.get("tokenizer"):
        tok_sig = compute_file_sig(_resolve(cfg_data.get("tokenizer")), "tokenizer")
        if not is_valid_identity_value(tok_sig):
            template_missing = True
        else:
            th.update(f"tokenizer:{tok_sig}\n".encode("utf-8"))

    args_list = list(checkpoint.get("args") or [])
    cfg_args_list = list(cfg_data.get("args") or []) if isinstance(cfg_data, dict) else []
    for source_name, arg_seq in (("args", args_list), ("config_args", cfg_args_list)):
        for idx, arg in enumerate(arg_seq):
            if arg in ("--chat-template-file", "--expert-profile", "-md") and idx + 1 < len(arg_seq):
                ref_path = _resolve(arg_seq[idx + 1])
                ref_sig = compute_file_sig(ref_path, arg.lstrip("-"))
                if not is_valid_identity_value(ref_sig):
                    template_missing = True
                else:
                    th.update(f"{source_name}:{arg}:{ref_sig}\n".encode("utf-8"))

    th.update(
        json.dumps(
            {
                "args": args_list,
                "config_args": cfg_args_list,
                "env": checkpoint.get("env") or {},
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    template_sig = "template:unknown" if template_missing else f"template:{th.hexdigest()}"
    return model_sig, binary_sig, template_sig


def _find_compute_cmd() -> list[str] | None:
    """Locate the compute pool CLI (works both in interactive shells and under scheduled tasks)."""
    compute_mjs = os.path.expanduser(os.path.join("~", "Projects", "compute", "tools", "compute.mjs"))
    if os.path.isfile(compute_mjs):
        node_bin = shutil.which("node")
        if not node_bin and os.name == "nt":
            # Scheduled tasks may inherit a reduced PATH; probe standard Node install paths.
            for base in (
                os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages"),
                os.path.join(os.environ.get("PROGRAMFILES", r"C:\Program Files"), "nodejs"),
            ):
                if not base or not os.path.isdir(base):
                    continue
                direct = os.path.join(base, "node.exe")
                if os.path.isfile(direct):
                    node_bin = direct
                    break
                for entry in os.listdir(base):
                    if "NodeJS" in entry:
                        for sub in os.listdir(os.path.join(base, entry)):
                            cand = os.path.join(base, entry, sub, "node.exe")
                            if os.path.isfile(cand):
                                node_bin = cand
                                break
                        if node_bin:
                            break
        if node_bin:
            return [node_bin, compute_mjs]
    for name in ("compute", "compute.cmd"):
        found = shutil.which(name)
        if found:
            return [found]
    local_bin = os.path.expanduser(os.path.join("~", ".local", "bin", "compute.cmd" if os.name == "nt" else "compute"))
    if os.path.isfile(local_bin):
        return [local_bin]
    return None


def _humaneval_scorer_script() -> str | None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(repo_root, "tools", "humaneval_sandbox.ts")
    return script if os.path.isfile(script) else None


def _detect_compute_pool_sandbox(image: str = DEFAULT_SANDBOX_IMAGE) -> dict | None:
    """Probe the compute pool for a Docker-capable off-PC CPU node with verified --network=none."""
    compute_cmd = _find_compute_cmd()
    scorer_script = _humaneval_scorer_script()
    if not compute_cmd or not scorer_script:
        return None
    flags = 0x08000000 if os.name == "nt" else 0
    workdir = tempfile.mkdtemp(prefix="q4_he_probe_")
    try:
        shutil.copyfile(scorer_script, os.path.join(workdir, "humaneval_sandbox.ts"))
        probe_out = os.path.join(workdir, "probe.json")
        cmd = [
            *compute_cmd,
            "--cloud",
            "--cwd", workdir,
            "--out", "probe.json",
            "--",
            "bun", "humaneval_sandbox.ts",
            "--probe",
            "--image", image,
            "--out", "probe.json",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=45.0, creationflags=flags)
        if res.returncode != 0 or not os.path.isfile(probe_out):
            return None
        with open(probe_out, encoding="utf-8") as f:
            probe = json.load(f)
        if not (
            isinstance(probe, dict)
            and probe.get("ok") is True
            and probe.get("network_disabled_verified") is True
            and probe.get("docker_version")
        ):
            return None
        return {
            "kind": "compute-docker",
            "compute_cmd": compute_cmd,
            "scorer_script": scorer_script,
            "image": image,
            "host": probe.get("host"),
            "docker_version": probe.get("docker_version"),
            "network_probe_detail": probe.get("network_probe_detail"),
        }
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError):
        return None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def detect_humaneval_sandbox(image: str = DEFAULT_SANDBOX_IMAGE) -> dict | None:
    """Return OS-enforced disposable container sandbox descriptor if available, else None.

    Checks local Docker first, then off-PC compute-pool CPU Docker (--cloud, --network none).
    """
    docker_bin = shutil.which("docker")
    if docker_bin:
        flags = 0x08000000 if os.name == "nt" else 0
        try:
            info = subprocess.run(
                [docker_bin, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=5.0,
                creationflags=flags,
            )
            if info.returncode == 0 and (info.stdout or "").strip():
                img = subprocess.run(
                    [docker_bin, "image", "inspect", image],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    creationflags=flags,
                )
                if img.returncode == 0:
                    return {"kind": "docker", "binary": docker_bin, "image": image}
        except (OSError, subprocess.SubprocessError):
            pass
    return _detect_compute_pool_sandbox(image=image)


def build_docker_sandbox_cmd(workdir: str, sandbox: dict) -> list[str]:
    return [
        sandbox["binary"],
        "run",
        "--rm",
        "--network", "none",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "--memory", "256m",
        "--cpus", "1",
        "--pids-limit", "64",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m",
        "-v", f"{os.path.abspath(workdir)}:/work:ro",
        "-w", "/work",
        sandbox["image"],
        "python", "-I", "/work/solution.py",
    ]


def chat_completion(
    base_url: str,
    prompt: str,
    system: str,
    max_tokens: int = 512,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    model: str = "qwen4",
    timeout: float = 300.0,
    reasoning_effort: str | None = None,
):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if reasoning_effort and reasoning_effort != "none":
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        raise RuntimeError(f"chat_completion HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"chat_completion request failed: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"chat_completion returned invalid JSON: {exc} ({raw[:200]})") from exc
    wall_s = time.perf_counter() - t0
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"chat_completion missing choices: {str(data)[:200]}")
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
    return {
        "content": content,
        "wall_s": wall_s,
        "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n", 0)),
        "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n", 0)),
        "predicted_per_second": timings.get("predicted_per_second"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "draft_n": timings.get("draft_n", 0),
        "draft_n_accepted": timings.get("draft_n_accepted", 0),
    }


def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    code = blocks[-1] if blocks else text
    if f"def {entry_point}" in code:
        # Ensure imports from prompt are kept if missing
        header_lines = []
        for line in prompt.splitlines():
            if line.startswith(("from ", "import ")):
                header_lines.append(line)
        header = "\n".join(header_lines)
        return f"{header}\n\n{code}\n"
    # Otherwise treat as function body completion
    return f"{prompt}{code}\n"


def _minimal_subprocess_env(workdir: str) -> dict[str, str]:
    """Build a stripped environment for isolated HumanEval execution (no secrets/user env)."""
    py_dir = os.path.dirname(os.path.abspath(sys.executable))
    env: dict[str, str] = {
        "TEMP": workdir,
        "TMP": workdir,
        "TMPDIR": workdir,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    if os.name == "nt":
        sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        env["SYSTEMROOT"] = sys_root
        env["WINDIR"] = os.environ.get("WINDIR", sys_root)
        if "COMSPEC" in os.environ:
            env["COMSPEC"] = os.environ["COMSPEC"]
        env["PATH"] = os.pathsep.join([py_dir, os.path.join(sys_root, "System32")])
    else:
        env["PATH"] = os.pathsep.join([py_dir, "/usr/bin", "/bin"])
    return env


def run_humaneval_batch(
    tasks: list[dict],
    sandbox: dict,
    timeout: float = 5.0,
) -> list[tuple[bool, str | None]]:
    """Score a batch of HumanEval scripts inside a single off-PC compute-pool Docker job.

    Each task runs in its own fresh disposable --network=none container. Raises RuntimeError
    if the remote job fails or omits any task result (fail-closed).
    """
    if not tasks:
        return []
    if sandbox.get("kind") != "compute-docker":
        raise ValueError(f"run_humaneval_batch requires compute-docker sandbox, got {sandbox.get('kind')!r}")

    flags = 0x08000000 if os.name == "nt" else 0
    workdir = tempfile.mkdtemp(prefix="q4_he_batch_")
    try:
        shutil.copyfile(sandbox["scorer_script"], os.path.join(workdir, "humaneval_sandbox.ts"))
        payload = [
            {
                "index": idx,
                "task_id": str(t.get("task_id") or f"task/{idx}"),
                "script": str(t["script"]),
                "timeout_s": float(t.get("timeout_s", timeout)),
            }
            for idx, t in enumerate(tasks)
        ]
        with open(os.path.join(workdir, "tasks.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f)
        results_path = os.path.join(workdir, "results.json")
        cmd = [
            *sandbox["compute_cmd"],
            "--cloud",
            "--cwd", workdir,
            "--out", "results.json",
            "--",
            "bun", "humaneval_sandbox.ts",
            "--in", "tasks.json",
            "--out", "results.json",
            "--image", sandbox["image"],
            "--timeout", str(timeout),
        ]
        overall_timeout = max(90.0, len(tasks) * (timeout + 1.5) + 60.0)
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=overall_timeout, creationflags=flags)
        if res.returncode != 0 or not os.path.isfile(results_path):
            tail = (res.stderr or res.stdout or "").strip()[-400:]
            raise RuntimeError(f"compute-docker HumanEval batch failed (exit {res.returncode}): {tail}")
        with open(results_path, encoding="utf-8") as f:
            data = json.load(f)
        raw_results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(raw_results, list) or len(raw_results) != len(tasks):
            raise RuntimeError(
                f"compute-docker HumanEval batch returned {len(raw_results) if isinstance(raw_results, list) else 'invalid'} "
                f"results for {len(tasks)} tasks"
            )
        by_idx = {int(r["index"]): r for r in raw_results if isinstance(r, dict) and "index" in r}
        ordered: list[tuple[bool, str | None]] = []
        for idx in range(len(tasks)):
            row = by_idx.get(idx)
            if row is None:
                raise RuntimeError(f"compute-docker HumanEval batch missing result for index {idx}")
            ordered.append((bool(row.get("passed", False)), row.get("eval_error")))
        return ordered
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def run_humaneval_isolated(
    prompt: str,
    test: str,
    entry_point: str,
    response: str,
    timeout: float = 5.0,
    allow_unsafe_local_exec: bool = False,
    sandbox: dict | None = None,
) -> tuple[bool, str | None]:
    """Execute generated HumanEval code in an OS-enforced disposable network-disabled sandbox.

    Refuses to silently fall back to unsandboxed host execution unless
    allow_unsafe_local_exec=True is explicitly requested for non-gate debugging.
    """
    active_sandbox = sandbox if sandbox is not None else detect_humaneval_sandbox()
    if active_sandbox is None and not allow_unsafe_local_exec:
        raise SandboxUnavailableError(SANDBOX_MISSING_REASON)

    code = extract_python_code(response, prompt, entry_point)
    script = f"{code}\n\n{test}\n\ncheck({entry_point})\n"
    if active_sandbox is not None and active_sandbox.get("kind") == "compute-docker":
        return run_humaneval_batch(
            [{"task_id": entry_point, "script": script, "timeout_s": timeout}],
            active_sandbox,
            timeout=timeout,
        )[0]

    workdir = tempfile.mkdtemp(prefix="q4_he_")
    script_path = os.path.join(workdir, "solution.py")
    try:
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script)
        if active_sandbox is not None:
            cmd = build_docker_sandbox_cmd(workdir, active_sandbox)
            run_kwargs = {
                "capture_output": True,
                "text": True,
                "timeout": timeout,
                "creationflags": 0x08000000 if os.name == "nt" else 0,
            }
        else:
            cmd = [sys.executable, "-I", script_path]
            run_kwargs = {
                "cwd": workdir,
                "env": _minimal_subprocess_env(workdir),
                "capture_output": True,
                "text": True,
                "timeout": timeout,
                "creationflags": 0x08000000 if os.name == "nt" else 0,
            }
        r = subprocess.run(cmd, **run_kwargs)
        if r.returncode == 0:
            return True, None
        detail_lines = (r.stderr or r.stdout or "").strip().splitlines()
        detail = detail_lines[-1][:200] if detail_lines else f"exit code {r.returncode}"
        return False, detail
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout}s"
    except Exception as exc:
        return False, str(exc)[:200]
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def check_humaneval(
    prompt: str,
    test: str,
    entry_point: str,
    response: str,
    timeout: float = 5.0,
    allow_unsafe_local_exec: bool = False,
    sandbox: dict | None = None,
) -> bool:
    passed, _ = run_humaneval_isolated(
        prompt, test, entry_point, response,
        timeout=timeout,
        allow_unsafe_local_exec=allow_unsafe_local_exec,
        sandbox=sandbox,
    )
    return passed


def extract_gsm8k_number(text: str) -> str | None:
    # Prefer #### <num> or \boxed{<num>} or last number
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if not m:
        m = re.search(r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None


ReuseKey = tuple[str, str, str, str, int, str, str, str]


def load_reuse_index(path: str | None) -> dict[ReuseKey, dict]:
    """Load completed per-task outcomes from a prior eval JSON or JSONL file.

    Keyed by immutable per-task content identity:
      (model_sig, binary_sig, template_sig, mode, max_tokens, task_id, task_content_sha256, scorer_version)
    Entries with a non-None infrastructure `error`, missing/unknown identity fields, or missing
    per-task `task_content_sha256` are never reused.
    """
    if not path:
        return {}
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Prior results file not found: {path}")
    with open(path, encoding="utf-8") as f:
        raw = f.read().strip()
    if not raw:
        return {}

    records = []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            records.append(parsed)
        elif isinstance(parsed, list):
            records.extend(r for r in parsed if isinstance(r, dict))
    except json.JSONDecodeError:
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)

    index: dict[ReuseKey, dict] = {}
    for rec in records:
        parent = rec["eval"] if isinstance(rec.get("eval"), dict) else rec
        tasks = parent.get("tasks")
        if not isinstance(tasks, list):
            continue
        fb_model_sig = parent.get("model_sig")
        fb_binary_sig = parent.get("binary_sig")
        fb_template_sig = parent.get("template_sig")
        fb_mode = parent.get("mode")
        fb_max_tokens = parent.get("max_tokens")
        fb_scorer_ver = parent.get("scorer_version")
        for t in tasks:
            if not isinstance(t, dict):
                continue
            if t.get("error") is not None:
                continue
            model_sig = t.get("model_sig") or fb_model_sig
            binary_sig = t.get("binary_sig") or fb_binary_sig
            template_sig = t.get("template_sig") or fb_template_sig
            mode = t.get("mode") or fb_mode
            max_tokens = t.get("max_tokens") if t.get("max_tokens") is not None else fb_max_tokens
            task_id = t.get("task_id")
            task_content_sha256 = t.get("task_content_sha256")
            scorer_ver = t.get("scorer_version") or fb_scorer_ver
            if is_reusable_identity(
                model_sig,
                binary_sig,
                template_sig,
                mode,
                max_tokens,
                task_id,
                task_content_sha256,
                scorer_ver,
            ):
                key: ReuseKey = (
                    model_sig,
                    binary_sig,
                    template_sig,
                    mode,
                    max_tokens,
                    task_id,
                    task_content_sha256,
                    scorer_ver,
                )
                index[key] = t
    return index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--candidate-id", default="", help="Logical candidate identifier (defaults to --model)")
    ap.add_argument("--mode", choices=["xhigh", "direct"], default="", help="Evaluation mode (xhigh or direct)")
    ap.add_argument("--reasoning-effort", default="", help="Reasoning effort tag (defaults to 'xhigh' for xhigh mode, 'none' for direct)")
    ap.add_argument("--datasets", default="", help="Dataset JSON path (defaults to bench/datasets_full.json with --full, else bench/datasets.json)")
    ap.add_argument("--n-he", type=int, default=15)
    ap.add_argument("--n-gsm", type=int, default=15)
    ap.add_argument("--full", action="store_true", help="Run full benchmark (164 HumanEval + 300 GSM8K)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--model-sig", default="", help="Immutable model weight signature for result reuse")
    ap.add_argument("--binary-sig", default="", help="Immutable binary signature for result reuse")
    ap.add_argument("--template-sig", default="", help="Immutable chat template/config signature for result reuse")
    ap.add_argument("--model-path", default="", help="Optional model file path to derive --model-sig")
    ap.add_argument("--binary-path", default="", help="Optional binary file path to derive --binary-sig")
    ap.add_argument("--template-path", default="", help="Optional template file path to derive --template-sig")
    ap.add_argument("--label", default="run")
    ap.add_argument("--reuse-results", default="", help="Prior eval JSON/JSONL file to reuse matching completed tasks")
    ap.add_argument("--min-combined-pct", type=float, default=None, help="Optional pass threshold on combined_pct")
    ap.add_argument(
        "--allow-unsafe-local-exec",
        action="store_true",
        help="Non-gate debugging only: allow unsandboxed local Python execution when no OS sandbox is available",
    )
    ap.add_argument("--out", default="")
    ap.add_argument("--record", help="append the completed score to the shared results JSONL")
    args = ap.parse_args(argv)
    summary = evaluate(args)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        tmp_out = f"{args.out}.tmp.{os.getpid()}"
        with open(tmp_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        os.replace(tmp_out, args.out)
    if args.record:
        rec_dir = os.path.dirname(os.path.abspath(args.record))
        if rec_dir:
            os.makedirs(rec_dir, exist_ok=True)
        with open(args.record, "a", encoding="utf-8") as output:
            output.write(json.dumps({"label": args.label, "model": args.model, "eval": summary,
                                     "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
    status = summary.get("status")
    if status == "PASS":
        return 0
    if status == "FAIL":
        return 1
    return 2


def evaluate(args, report=print):
    full = bool(getattr(args, "full", False))
    datasets_path = resolve_datasets_path(getattr(args, "datasets", ""), full=full)
    if not os.path.isfile(datasets_path):
        kind = "Full datasets" if full else "Datasets"
        raise FileNotFoundError(f"{kind} file not found: {datasets_path}")
    with open(datasets_path, encoding="utf-8") as f:
        ds = json.load(f)
    if not isinstance(ds, dict) or "humaneval" not in ds or "gsm8k" not in ds:
        raise ValueError(f"Datasets file {datasets_path} must contain 'humaneval' and 'gsm8k' lists")
    if full:
        avail_he = len(ds["humaneval"])
        avail_gsm = len(ds["gsm8k"])
        if avail_he < FULL_HE_COUNT or avail_gsm < FULL_GSM_COUNT:
            raise ValueError(
                f"Full dataset {datasets_path} is short: found {avail_he} HumanEval (need {FULL_HE_COUNT}) "
                f"and {avail_gsm} GSM8K (need {FULL_GSM_COUNT})"
            )

    candidate_id = getattr(args, "candidate_id", "") or args.model
    explicit_mode = getattr(args, "mode", "") or ""
    if explicit_mode:
        if explicit_mode not in ("xhigh", "direct"):
            raise ValueError(f"Unsupported mode {explicit_mode!r}; expected 'xhigh' or 'direct'")
        mode = explicit_mode
        thinking = (mode == "xhigh")
        reasoning_effort = getattr(args, "reasoning_effort", "") or ("xhigh" if mode == "xhigh" else "none")
    else:
        thinking = bool(getattr(args, "thinking", False))
        reasoning_effort = getattr(args, "reasoning_effort", "") or ("high" if thinking else "none")
        mode = reasoning_effort if reasoning_effort not in ("", "none") else ("xhigh" if thinking else "direct")

    max_tokens = int(args.max_tokens)
    n_he = FULL_HE_COUNT if full else int(args.n_he)
    n_gsm = FULL_GSM_COUNT if full else int(args.n_gsm)

    model_sig = (
        getattr(args, "model_sig", "")
        or (compute_model_sig(args.model_path) if getattr(args, "model_path", "") else "model:unknown")
    )
    binary_sig = (
        getattr(args, "binary_sig", "")
        or (compute_file_sig(args.binary_path, "binary") if getattr(args, "binary_path", "") else "binary:unknown")
    )
    template_sig = (
        getattr(args, "template_sig", "")
        or (compute_file_sig(args.template_path, "template") if getattr(args, "template_path", "") else "template:unknown")
    )
    dataset_sig = compute_dataset_sig(datasets_path)

    allow_unsafe = bool(getattr(args, "allow_unsafe_local_exec", False))
    reuse_path = getattr(args, "reuse_results", "") or None
    min_combined_pct = getattr(args, "min_combined_pct", None)
    reuse_index = load_reuse_index(reuse_path)

    he_items = ds["humaneval"][:n_he]
    gsm_items = ds["gsm8k"][:n_gsm]
    if full and (len(he_items) != FULL_HE_COUNT or len(gsm_items) != FULL_GSM_COUNT):
        raise ValueError(
            f"Full benchmark requires {FULL_HE_COUNT} HumanEval + {FULL_GSM_COUNT} GSM8K tasks; "
            f"got {len(he_items)} + {len(gsm_items)}"
        )

    # GSM8K needs no sandbox; only probe HumanEval sandbox when HumanEval tasks exist.
    sandbox = detect_humaneval_sandbox() if he_items else None
    used_unsafe_local = bool(he_items and sandbox is None and allow_unsafe)
    scorer_version = SCORER_VERSION_UNSAFE_LOCAL if used_unsafe_local else SCORER_VERSION_SANDBOX

    def _task_key(task_id: str, task_content_sha256: str) -> ReuseKey | None:
        if not is_reusable_identity(
            model_sig,
            binary_sig,
            template_sig,
            mode,
            max_tokens,
            task_id,
            task_content_sha256,
            scorer_version,
        ):
            return None
        return (model_sig, binary_sig, template_sig, mode, max_tokens, task_id, task_content_sha256, scorer_version)

    he_hashes = [compute_task_content_sha256("humaneval", item) for item in he_items]
    gsm_hashes = [compute_task_content_sha256("gsm8k", item) for item in gsm_items]
    planned_he_keys = [
        _task_key(item.get("task_id") or item.get("id") or f"humaneval/{i}", he_hashes[i])
        for i, item in enumerate(he_items)
    ]
    planned_gsm_keys = [
        _task_key(item.get("task_id") or item.get("id") or f"gsm8k/{i}", gsm_hashes[i])
        for i, item in enumerate(gsm_items)
    ]
    needs_he_scoring = any(key is None or key not in reuse_index for key in planned_he_keys)
    needs_gsm_scoring = any(key is None or key not in reuse_index for key in planned_gsm_keys)
    he_sandbox_missing = bool(needs_he_scoring and sandbox is None and not allow_unsafe)
    needs_live_calls = (needs_he_scoring and not he_sandbox_missing) or needs_gsm_scoring

    if he_sandbox_missing and not needs_gsm_scoring:
        expected_tasks = len(he_items) + len(gsm_items)
        return {
            "label": args.label,
            "candidate_id": candidate_id,
            "datasets_path": datasets_path,
            "mode": mode,
            "reasoning_effort": reasoning_effort,
            "max_tokens": max_tokens,
            "model_sig": model_sig,
            "binary_sig": binary_sig,
            "template_sig": template_sig,
            "dataset_sig": dataset_sig,
            "scorer_version": scorer_version,
            "sandbox": None,
            "unsafe_local_exec": False,
            "promotion_eligible": False,
            "status": "INCOMPLETE",
            "reason": SANDBOX_MISSING_REASON,
            "complete": False,
            "expected_tasks": expected_tasks,
            "completed_tasks": 0,
            "error_tasks": 0,
            "reused_tasks": 0,
            "humaneval_pass": 0,
            "humaneval_total": len(he_items),
            "humaneval_pct": 0.0,
            "gsm8k_pass": 0,
            "gsm8k_total": len(gsm_items),
            "gsm8k_pct": 0.0,
            "combined_pct": 0.0,
            "avg_decode_tps": 0.0,
            "avg_prefill_tps": 0.0,
            "total_gen_tokens": 0,
            "total_wall_s": 0.0,
            "draft_accept_rate": None,
            "tasks": [],
        }

    if needs_live_calls:
        chat_completion(args.url, "Say OK.", "Be concise.", max_tokens=16, enable_thinking=False, model=args.model)

    identity_fields = {
        "model_sig": model_sig,
        "binary_sig": binary_sig,
        "template_sig": template_sig,
        "mode": mode,
        "max_tokens": max_tokens,
        "dataset_sig": dataset_sig,
        "scorer_version": scorer_version,
    }

    he_pass = 0
    gsm_pass = 0
    decode_tps_list = []
    prefill_tps_list = []
    total_gen_toks = 0
    total_wall_s = 0.0
    total_draft = 0
    total_accepted = 0
    reused_tasks = 0
    error_tasks = 0
    tasks_out = []

    batch_mode = bool(sandbox is not None and sandbox.get("kind") == "compute-docker")
    pending_he_batch: list[tuple[int, dict, dict, str]] = []

    for i, item in enumerate(he_items):
        task_id = item.get("task_id") or item.get("id") or f"humaneval/{i}"
        task_hash = he_hashes[i]
        key = planned_he_keys[i]
        if key is not None and key in reuse_index:
            prior = reuse_index[key]
            ok = bool(prior.get("passed", False))
            tokens = int(prior.get("tokens", 0) or 0)
            wall_s = float(prior.get("wall_s", 0.0) or 0.0)
            pred_tps = prior.get("predicted_per_second")
            pp_tps = prior.get("prompt_per_second")
            draft_n = int(prior.get("draft_n", 0) or 0)
            draft_acc = int(prior.get("draft_n_accepted", 0) or 0)
            reused_tasks += 1
            he_pass += int(ok)
            if pred_tps:
                decode_tps_list.append(pred_tps)
            if pp_tps:
                prefill_tps_list.append(pp_tps)
            total_gen_toks += tokens
            total_wall_s += wall_s
            total_draft += draft_n
            total_accepted += draft_acc
            tasks_out.append({
                "task_id": task_id,
                "task_content_sha256": task_hash,
                "suite": "humaneval",
                "passed": ok,
                "error": None,
                "tokens": tokens,
                "wall_s": round(wall_s, 3),
                "reasoning_effort": reasoning_effort,
                "candidate_id": candidate_id,
                **identity_fields,
                "reused": True,
                "predicted_per_second": pred_tps,
                "prompt_per_second": pp_tps,
                "draft_n": draft_n,
                "draft_n_accepted": draft_acc,
            })
            report(f"[HE {i+1:02d}/{len(he_items)}] {'PASS' if ok else 'FAIL'} (reused) | {tokens:3d} tok | {pred_tps or 0:6.1f} t/s", flush=True)
            continue

        if he_sandbox_missing:
            error_tasks += 1
            tasks_out.append({
                "task_id": task_id,
                "task_content_sha256": task_hash,
                "suite": "humaneval",
                "passed": False,
                "error": SANDBOX_MISSING_REASON,
                "tokens": 0,
                "wall_s": 0.0,
                "reasoning_effort": reasoning_effort,
                "candidate_id": candidate_id,
                **identity_fields,
                "reused": False,
            })
            report(f"[HE {i+1:02d}/{len(he_items)}] SKIP ({SANDBOX_MISSING_REASON})", flush=True)
            continue

        p = (
            "Complete the following Python function. Return ONLY a single ```python code block "
            "containing the complete function definition.\n\n"
            f"```python\n{item['prompt']}```"
        )
        t0 = time.perf_counter()
        try:
            res = chat_completion(
                args.url,
                p,
                "You are an expert Python programmer.",
                max_tokens=max_tokens,
                enable_thinking=thinking,
                model=args.model,
                reasoning_effort=reasoning_effort,
            )
        except Exception as exc:
            wall_s = time.perf_counter() - t0
            error_tasks += 1
            total_wall_s += wall_s
            tasks_out.append({
                "task_id": task_id,
                "task_content_sha256": task_hash,
                "suite": "humaneval",
                "passed": False,
                "error": str(exc),
                "tokens": 0,
                "wall_s": round(wall_s, 3),
                "reasoning_effort": reasoning_effort,
                "candidate_id": candidate_id,
                **identity_fields,
                "reused": False,
            })
            report(f"[HE {i+1:02d}/{len(he_items)}] ERROR ({exc})", flush=True)
            continue

        if res["predicted_per_second"]:
            decode_tps_list.append(res["predicted_per_second"])
        if res["prompt_per_second"]:
            prefill_tps_list.append(res["prompt_per_second"])
        total_gen_toks += res["completion_tokens"]
        total_wall_s += res["wall_s"]
        total_draft += res["draft_n"]
        total_accepted += res["draft_n_accepted"]
        task_rec = {
            "task_id": task_id,
            "task_content_sha256": task_hash,
            "suite": "humaneval",
            "passed": False,
            "error": None,
            "tokens": res["completion_tokens"],
            "wall_s": round(res["wall_s"], 3),
            "reasoning_effort": reasoning_effort,
            "candidate_id": candidate_id,
            **identity_fields,
            "reused": False,
            "predicted_per_second": res["predicted_per_second"],
            "prompt_per_second": res["prompt_per_second"],
            "draft_n": res["draft_n"],
            "draft_n_accepted": res["draft_n_accepted"],
        }
        if batch_mode:
            code = extract_python_code(res["content"], item["prompt"], item["entry_point"])
            script = f"{code}\n\n{item['test']}\n\ncheck({item['entry_point']})\n"
            tasks_out.append(task_rec)
            pending_he_batch.append((i, item, task_rec, script))
            report(f"[HE {i+1:02d}/{len(he_items)}] GEN  | {res['completion_tokens']:3d} tok | {res['predicted_per_second'] or 0:6.1f} t/s", flush=True)
        else:
            ok, eval_err = run_humaneval_isolated(
                item["prompt"], item["test"], item["entry_point"], res["content"],
                allow_unsafe_local_exec=allow_unsafe,
                sandbox=sandbox,
            )
            he_pass += int(ok)
            task_rec["passed"] = ok
            if eval_err:
                task_rec["eval_error"] = eval_err
            tasks_out.append(task_rec)
            report(f"[HE {i+1:02d}/{len(he_items)}] {'PASS' if ok else 'FAIL'} | {res['completion_tokens']:3d} tok | {res['predicted_per_second'] or 0:6.1f} t/s", flush=True)

    if pending_he_batch and sandbox is not None:
        report(
            f"[HE SCORE] scoring {len(pending_he_batch)} tasks in {sandbox['kind']} "
            f"({sandbox.get('host') or 'remote'}, --network none)...",
            flush=True,
        )
        try:
            batch_outcomes = run_humaneval_batch(
                [{"task_id": rec["task_id"], "script": script} for _, _, rec, script in pending_he_batch],
                sandbox,
            )
        except Exception as exc:
            for idx_i, _, rec, _ in pending_he_batch:
                rec["passed"] = False
                rec["error"] = str(exc)
                error_tasks += 1
                report(f"[HE {idx_i+1:02d}/{len(he_items)}] SANDBOX_ERROR ({exc})", flush=True)
        else:
            for (idx_i, _, rec, _), (ok, eval_err) in zip(pending_he_batch, batch_outcomes):
                rec["passed"] = ok
                if eval_err:
                    rec["eval_error"] = eval_err
                he_pass += int(ok)
                report(
                    f"[HE {idx_i+1:02d}/{len(he_items)}] {'PASS' if ok else 'FAIL'} "
                    f"| {rec['tokens']:3d} tok | {rec['predicted_per_second'] or 0:6.1f} t/s",
                    flush=True,
                )

    for i, item in enumerate(gsm_items):
        task_id = item.get("task_id") or item.get("id") or f"gsm8k/{i}"
        task_hash = gsm_hashes[i]
        key = planned_gsm_keys[i]
        if key is not None and key in reuse_index:
            prior = reuse_index[key]
            ok = bool(prior.get("passed", False))
            tokens = int(prior.get("tokens", 0) or 0)
            wall_s = float(prior.get("wall_s", 0.0) or 0.0)
            pred_tps = prior.get("predicted_per_second")
            pp_tps = prior.get("prompt_per_second")
            draft_n = int(prior.get("draft_n", 0) or 0)
            draft_acc = int(prior.get("draft_n_accepted", 0) or 0)
            reused_tasks += 1
            gsm_pass += int(ok)
            if pred_tps:
                decode_tps_list.append(pred_tps)
            if pp_tps:
                prefill_tps_list.append(pp_tps)
            total_gen_toks += tokens
            total_wall_s += wall_s
            total_draft += draft_n
            total_accepted += draft_acc
            tasks_out.append({
                "task_id": task_id,
                "task_content_sha256": task_hash,
                "suite": "gsm8k",
                "passed": ok,
                "error": None,
                "tokens": tokens,
                "wall_s": round(wall_s, 3),
                "reasoning_effort": reasoning_effort,
                "candidate_id": candidate_id,
                **identity_fields,
                "reused": True,
                "predicted_per_second": pred_tps,
                "prompt_per_second": pp_tps,
                "draft_n": draft_n,
                "draft_n_accepted": draft_acc,
            })
            report(f"[GSM {i+1:02d}/{len(gsm_items)}] {'PASS' if ok else 'FAIL'} (reused) | {tokens:3d} tok | {pred_tps or 0:6.1f} t/s", flush=True)
            continue

        p = (
            f"{item['question']}\n\n"
            "Solve step by step concisely, then end your response with: #### <final numeric answer>"
        )
        t0 = time.perf_counter()
        try:
            res = chat_completion(
                args.url,
                p,
                "You are an expert math problem solver.",
                max_tokens=max_tokens,
                enable_thinking=thinking,
                model=args.model,
                reasoning_effort=reasoning_effort,
            )
        except Exception as exc:
            wall_s = time.perf_counter() - t0
            error_tasks += 1
            total_wall_s += wall_s
            tasks_out.append({
                "task_id": task_id,
                "task_content_sha256": task_hash,
                "suite": "gsm8k",
                "passed": False,
                "error": str(exc),
                "tokens": 0,
                "wall_s": round(wall_s, 3),
                "reasoning_effort": reasoning_effort,
                "candidate_id": candidate_id,
                **identity_fields,
                "reused": False,
            })
            report(f"[GSM {i+1:02d}/{len(gsm_items)}] ERROR ({exc})", flush=True)
            continue

        pred = extract_gsm8k_number(res["content"])
        try:
            ok = pred is not None and abs(float(pred) - float(item["answer"])) < 1e-4
        except Exception:
            ok = pred == item["answer"]
        gsm_pass += int(ok)
        if res["predicted_per_second"]:
            decode_tps_list.append(res["predicted_per_second"])
        if res["prompt_per_second"]:
            prefill_tps_list.append(res["prompt_per_second"])
        total_gen_toks += res["completion_tokens"]
        total_wall_s += res["wall_s"]
        total_draft += res["draft_n"]
        total_accepted += res["draft_n_accepted"]
        tasks_out.append({
            "task_id": task_id,
            "task_content_sha256": task_hash,
            "suite": "gsm8k",
            "passed": ok,
            "error": None,
            "tokens": res["completion_tokens"],
            "wall_s": round(res["wall_s"], 3),
            "reasoning_effort": reasoning_effort,
            "candidate_id": candidate_id,
            **identity_fields,
            "reused": False,
            "predicted_per_second": res["predicted_per_second"],
            "prompt_per_second": res["prompt_per_second"],
            "draft_n": res["draft_n"],
            "draft_n_accepted": res["draft_n_accepted"],
        })
        report(f"[GSM {i+1:02d}/{len(gsm_items)}] {'PASS' if ok else 'FAIL'} (pred={pred} gold={item['answer']}) | {res['completion_tokens']:3d} tok | {res['predicted_per_second'] or 0:6.1f} t/s", flush=True)

    expected_tasks = len(he_items) + len(gsm_items)
    completed_tasks = expected_tasks - error_tasks
    complete = expected_tasks > 0 and error_tasks == 0 and completed_tasks == expected_tasks
    passed_tasks = he_pass + gsm_pass
    exact_combined_pct = (100.0 * passed_tasks / expected_tasks) if expected_tasks > 0 else 0.0
    combined_pct = round(exact_combined_pct, 1)
    valid_threshold = (
        min_combined_pct is not None
        and isinstance(min_combined_pct, (int, float))
        and not isinstance(min_combined_pct, bool)
        and math.isfinite(float(min_combined_pct))
        and 0.0 <= float(min_combined_pct) <= 100.0
    )
    promotion_eligible = False
    status_reason = None
    if min_combined_pct is not None and not valid_threshold:
        status = "INCOMPLETE"
        status_reason = f"invalid quality gate threshold min_combined_pct={min_combined_pct!r} (must be finite in [0, 100])"
    elif not complete:
        status = "INCOMPLETE"
        if he_sandbox_missing:
            status_reason = SANDBOX_MISSING_REASON
    elif used_unsafe_local or scorer_version == SCORER_VERSION_UNSAFE_LOCAL:
        status = "UNSAFE_DEBUG_ONLY"
        status_reason = UNSAFE_LOCAL_REASON
    elif not valid_threshold:
        status = "INCOMPLETE"
        status_reason = "no explicit quality gate threshold (--min-combined-pct) or baseline provided; unthresholded measurement is not promotion-eligible"
    elif passed_tasks * 100.0 < float(min_combined_pct) * expected_tasks:
        status = "FAIL"
        status_reason = f"combined score {passed_tasks}/{expected_tasks} ({exact_combined_pct:.4f}%) < {float(min_combined_pct)}%"
    else:
        status = "PASS"
        promotion_eligible = True

    avg_decode = sum(decode_tps_list) / len(decode_tps_list) if decode_tps_list else (total_gen_toks / max(total_wall_s, 1e-6))
    avg_prefill = sum(prefill_tps_list) / len(prefill_tps_list) if prefill_tps_list else 0.0
    summary = {
        "label": args.label,
        "candidate_id": candidate_id,
        "datasets_path": datasets_path,
        "reasoning_effort": reasoning_effort,
        **identity_fields,
        "sandbox": sandbox["kind"] if sandbox else None,
        "sandbox_host": sandbox.get("host") if sandbox else None,
        "sandbox_network": "none" if sandbox else None,
        "unsafe_local_exec": used_unsafe_local,
        "promotion_eligible": promotion_eligible,
        "status": status,
        "complete": complete,
        "expected_tasks": expected_tasks,
        "completed_tasks": completed_tasks,
        "error_tasks": error_tasks,
        "reused_tasks": reused_tasks,
        "humaneval_pass": he_pass,
        "humaneval_total": len(he_items),
        "humaneval_pct": round(100.0 * he_pass / max(len(he_items), 1), 1),
        "gsm8k_pass": gsm_pass,
        "gsm8k_total": len(gsm_items),
        "gsm8k_pct": round(100.0 * gsm_pass / max(len(gsm_items), 1), 1),
        "combined_pct": combined_pct,
        "min_combined_pct": min_combined_pct,
        "avg_decode_tps": round(avg_decode, 2),
        "avg_prefill_tps": round(avg_prefill, 2),
        "total_gen_tokens": total_gen_toks,
        "total_wall_s": round(total_wall_s, 2),
        "draft_accept_rate": round(100.0 * total_accepted / total_draft, 1) if total_draft else None,
        "tasks": tasks_out,
    }
    if status_reason:
        summary["reason"] = status_reason
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
