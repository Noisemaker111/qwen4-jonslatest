#!/usr/bin/env python3
"""Move big Colab artifacts straight to the VPS without touching this PC or the Colab VM proxy.

The Colab VM serves files over a Range-capable HTTP server behind a Cloudflare quick tunnel
(secret random path prefix); the VPS pulls each file with parallel Range requests, resumes on
drops, and checks SHA-256 against the shard's `.package.json` before marking it verified.

  python colab/relay_to_vps.py serve <session>                 # start/reuse server + tunnel, print URL
  python colab/relay_to_vps.py pull <session> <remote>... --dest /srv/qwen4/models/x   # detached VPS pull
  python colab/relay_to_vps.py status --dest /srv/qwen4/models/x
  python colab/relay_to_vps.py push <session> <remote>... --dest /srv/qwen4/models/x   # VM->VPS over SSH (big files)
  python colab/relay_to_vps.py push-status <session>
  python colab/relay_to_vps.py fetch <session> <vps file>... --dest /content/student   # VPS->VM over SSH (students)
  python colab/relay_to_vps.py fetch-status <session>
  python colab/relay_to_vps.py stop <session>                  # kill server + tunnel, drop the push key on the VPS

Use `push` for multi-GB shards: the quick tunnel measured ~50 KB/s per connection on a 29 GB shard
(2026-12-06), while SSH push from the VM measured ~20 MB/s per stream, ~30 MB/s with 4 streams.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
COLAB_EXE = ROOT / "tools" / "venv" / "Scripts" / "colab.exe"
VPS_HOST = "qwen4"
VPS_FETCHER = "/srv/qwen4/fetch_ranges.py"
SERVE_ROOT = "/content"
PORT = 8765

# Runs on the Colab VM. HEAD + single-range GET via sendfile; everything outside /<token>/ is 404.
RANGE_SERVER = r'''
import os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote
ROOT, TOKEN, PORT = sys.argv[1], sys.argv[2], int(sys.argv[3])
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _path(self):
        pre = "/" + TOKEN + "/"
        if not self.path.startswith(pre): return None
        p = os.path.realpath(os.path.join(ROOT, unquote(self.path[len(pre):].split("?")[0])))
        if not p.startswith(os.path.realpath(ROOT) + os.sep) or not os.path.isfile(p): return None
        return p
    def _head(self, send_body):
        p = self._path()
        if p is None:
            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
        size = os.path.getsize(p); start, end = 0, size - 1; status = 200
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].partition("-")
            start = int(a) if a else max(0, size - int(b))
            end = min(int(b), size - 1) if (a and b) else size - 1
            if start > end or start >= size:
                self.send_response(416); self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0"); self.end_headers(); return
            status = 206
        n = end - start + 1
        self.send_response(status)
        self.send_header("Accept-Ranges", "bytes"); self.send_header("Content-Length", str(n))
        self.send_header("Content-Type", "application/octet-stream")
        if status == 206: self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if send_body:
            with open(p, "rb") as f:
                self.wfile.flush(); self.connection.sendfile(f, start, n)
    def do_HEAD(self): self._head(False)
    def do_GET(self): self._head(True)
ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
'''

# Runs once on the VM through `colab exec`: start (or reuse) server + quick tunnel, wait for its URL.
VM_START = r'''
import json, os, re, secrets, subprocess, time, urllib.request
state_p = "/content/relay/state.json"
os.makedirs("/content/relay", exist_ok=True)
def alive(pid):
    try: os.kill(pid, 0); return True
    except Exception: return False
st = json.load(open(state_p)) if os.path.exists(state_p) else {}
if st and alive(st.get("server_pid", -1)) and alive(st.get("tunnel_pid", -1)) and st.get("url"):
    print("RELAY", json.dumps(st)); raise SystemExit(0)
for k in ("server_pid", "tunnel_pid"):
    if st.get(k) and alive(st[k]):
        os.kill(st[k], 9)
cf = "/content/relay/cloudflared"
if not os.path.exists(cf):
    urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", cf)
    os.chmod(cf, 0o755)
open("/content/relay/range_server.py", "w").write(SERVER_SRC)
token = secrets.token_hex(16)
dn = open(os.devnull, "rb")
srv = subprocess.Popen(["python3", "/content/relay/range_server.py", ROOT, token, str(PORT)], stdin=dn,
                       stdout=open("/content/relay/server.log", "wb"), stderr=subprocess.STDOUT, start_new_session=True)
tlog = "/content/relay/tunnel.log"
tun = subprocess.Popen([cf, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"], stdin=dn,
                       stdout=open(tlog, "wb"), stderr=subprocess.STDOUT, start_new_session=True)
url = None
deadline = time.time() + 90
while time.time() < deadline and url is None:
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open(tlog, errors="replace").read())
    if m: url = m.group(0)
    elif tun.poll() is not None: break
    else: time.sleep(0.5)
if url is None:
    raise SystemExit("tunnel did not come up:\n" + open(tlog, errors="replace").read()[-2000:])
st = {"url": url, "token": token, "server_pid": srv.pid, "tunnel_pid": tun.pid, "root": ROOT,
      "cloudflared": subprocess.run([cf, "--version"], capture_output=True, text=True).stdout.strip()}
json.dump(st, open(state_p, "w"))
print("RELAY", json.dumps(st))
'''

VM_STOP = r'''
import json, os
p = "/content/relay/state.json"
st = json.load(open(p)) if os.path.exists(p) else {}
for k in ("server_pid", "tunnel_pid"):
    try: os.kill(st[k], 9); print("killed", k, st[k])
    except Exception: pass
if os.path.exists(p): os.remove(p)
'''

# Runs on the VPS (detached): parallel Range pull with per-part resume, SHA-256 check, atomic rename.
FETCHER = r'''
import hashlib, json, os, sys, threading, time, urllib.request
url, dest, parts, expect_sha = sys.argv[1], sys.argv[2], int(sys.argv[3]), (sys.argv[4] if len(sys.argv) > 4 else "")
partial, statep, logp = dest + ".partial", dest + ".parts.json", dest + ".log"
def log(msg):
    with open(logp, "a") as f: f.write(time.strftime("%H:%M:%S ") + msg + "\n")
req = urllib.request.Request(url, method="HEAD")
size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])
if os.path.exists(statep) and os.path.exists(partial) and json.load(open(statep)).get("size") == size:
    st = json.load(open(statep))
else:
    span = -(-size // parts)
    st = {"size": size, "parts": [[i * span, min(size, (i + 1) * span), i * span] for i in range(parts)]}
    with open(partial, "wb") as f: f.truncate(size)
fd = os.open(partial, os.O_WRONLY)
lock = threading.Lock()
def worker(idx):
    a, b, _ = st["parts"][idx]
    tries = 0
    while True:
        with lock: cur = st["parts"][idx][2]
        if cur >= b: return
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={cur}-{b - 1}"}), timeout=120)
            if r.status != 206: raise RuntimeError(f"status {r.status}")
            while True:
                chunk = r.read(8 << 20)
                if not chunk: break
                os.pwrite(fd, chunk, cur); cur += len(chunk)
                with lock: st["parts"][idx][2] = cur
            tries = 0
        except Exception as e:
            tries += 1
            log(f"part {idx} at {cur}: {e!r} (retry {tries})")
            if tries > 40: raise
            time.sleep(min(30, 2 * tries))
ths = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(len(st["parts"]))]
t0 = time.time(); start_done = sum(p[2] - p[0] for p in st["parts"])
for t in ths: t.start()
while any(t.is_alive() for t in ths):
    next(t for t in ths if t.is_alive()).join(10)
    with lock:
        done = sum(p[2] - p[0] for p in st["parts"])
        json.dump(st, open(statep + ".tmp", "w")); os.replace(statep + ".tmp", statep)
    mbs = (done - start_done) / 1e6 / max(time.time() - t0, 1e-3)
    log(f"{done / 2**30:.2f}/{size / 2**30:.2f} GiB {100 * done / size:.1f}% {mbs:.1f} MB/s")
os.close(fd)
if sum(p[2] - p[0] for p in st["parts"]) != size:
    log("FAILED incomplete"); sys.exit(1)
h = hashlib.sha256()
with open(partial, "rb") as f:
    for chunk in iter(lambda: f.read(16 << 20), b""): h.update(chunk)
got = h.hexdigest()
if expect_sha and got != expect_sha:
    log(f"FAILED sha256 {got} != {expect_sha}"); sys.exit(2)
os.replace(partial, dest); os.remove(statep)
open(dest + ".verified", "w").write(f"{got} {size}\n")
log(f"VERIFIED sha256={got} bytes={size} in {time.time() - t0:.0f}s")
'''


# Runs on the VM (detached): split each file into byte ranges and stream every range over SSH straight
# into its offset of <dest>/<name>.partial; a failed range is resent whole. The VPS then hashes the file,
# checks it against the shard's package.json and renames it. Writes progress to /content/relay/push.log.
VM_PUSH = r'''
set -u
KEY=/content/relay/push_key; LOG=${LOG:-/content/relay/push.log}
SSHC="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o Compression=no -o ServerAliveInterval=15 -o BatchMode=yes $VPS"
log() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
push_range() {  # src dest_partial offset length
  local t
  for t in 1 2 3 4 5 6 7 8; do
    if dd if="$1" bs=8M iflag=skip_bytes,count_bytes skip=$3 count=$4 status=none \
       | $SSHC "dd of='$2' bs=8M oflag=seek_bytes seek=$3 conv=notrunc status=none"; then return 0; fi
    log "range $3+$4 of $(basename $1) failed (try $t)"; sleep $((t * 5))
  done
  return 1
}
for SRC in "$@"; do
  NAME=$(basename "$SRC"); PART="$DEST/$NAME.partial"; SIZE=$(stat -c %s "$SRC")
  HAVE=$($SSHC "cut -d' ' -f1 '$DEST/$NAME.verified' 2>/dev/null" || true)
  if [ -n "$HAVE" ] && [ "$HAVE" = "$(sha256sum "$SRC" | cut -d' ' -f1)" ]; then log "SKIP $NAME already verified"; continue; fi
  $SSHC "rm -f '$DEST/$NAME.verified'"
  $SSHC "mkdir -p '$DEST' && truncate -s $SIZE '$PART'"
  SPAN=$(( (SIZE + PARTS - 1) / PARTS )); T0=$(date +%s); pids=()
  for i in $(seq 0 $((PARTS - 1))); do
    OFF=$((i * SPAN)); LEN=$(( SIZE - OFF < SPAN ? SIZE - OFF : SPAN ))
    [ $LEN -gt 0 ] && { push_range "$SRC" "$PART" $OFF $LEN & pids+=($!); }
  done
  ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ] || { log "FAILED $NAME"; exit 1; }
  DT=$(( $(date +%s) - T0 )); log "SENT $NAME $SIZE bytes in ${DT}s ($(( SIZE / 1000000 / (DT > 0 ? DT : 1) )) MB/s)"
  PKG="$DEST/$NAME.package.json"
  RES=$($SSHC "cd '$DEST' && G=\$(sha256sum '$PART' | cut -d' ' -f1) && E=none; if [ -f '$PKG' ]; then E=\$(python3 -c \"import json;print(json.load(open('$PKG'))['shard1']['sha256'])\") || E=unreadable-package-json; fi; if [ \"\$E\" = none ] || [ \"\$G\" = \"\$E\" ]; then mv '$PART' '$NAME' && echo \"\$G $SIZE\" > '$NAME.verified' && echo VERIFIED \$G expect=\$E; else echo MISMATCH \$G != \$E; fi")
  log "$NAME $RES"
  case "$RES" in VERIFIED*) ;; *) exit 2;; esac
done
log "ALL DONE"
'''


# Runs on the VM (detached): the reverse of VM_PUSH. Each file's byte ranges come over SSH into <dest>/<name>.partial;
# the VM then hashes it against the VPS's `.verified` / `.package.json` sha256 before renaming it.
VM_FETCH = r'''
set -u
KEY=/content/relay/push_key; LOG=${LOG:-/content/relay/fetch.log}
SSHC="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o Compression=no -o ServerAliveInterval=15 -o BatchMode=yes $VPS"
log() { echo "$(date +%H:%M:%S) $*" >> $LOG; }
fetch_range() {  # src_on_vps dest_partial offset length
  local t
  for t in 1 2 3 4 5 6 7 8; do
    if $SSHC "dd if='$1' bs=8M iflag=skip_bytes,count_bytes skip=$3 count=$4 status=none" \
       | dd of="$2" bs=8M oflag=seek_bytes seek=$3 conv=notrunc status=none; then return 0; fi
    log "range $3+$4 of $(basename $1) failed (try $t)"; sleep $((t * 5))
  done
  return 1
}
mkdir -p "$DEST"
for SRC in "$@"; do
  NAME=$(basename "$SRC"); OUT="$DEST/$NAME"; PART="$OUT.partial"
  EXPECT=$($SSHC "f='$SRC'; if [ -f \"\$f.verified\" ]; then cut -d' ' -f1 \"\$f.verified\"; elif [ -f \"\$f.package.json\" ]; then python3 -c \"import json,sys;print(json.load(open(sys.argv[1]))['shard1']['sha256'])\" \"\$f.package.json\"; fi")
  if [ -s "$OUT" ] && [ -n "$EXPECT" ] && [ "$(cut -d' ' -f1 "$OUT.sha256" 2>/dev/null)" = "$EXPECT" ]; then log "SKIP $NAME already here"; continue; fi
  SIZE=$($SSHC "stat -c %s '$SRC'") || { log "FAILED $NAME: not on the VPS"; exit 1; }
  truncate -s "$SIZE" "$PART"
  SPAN=$(( (SIZE + PARTS - 1) / PARTS )); T0=$(date +%s); pids=()
  for i in $(seq 0 $((PARTS - 1))); do
    OFF=$((i * SPAN)); LEN=$(( SIZE - OFF < SPAN ? SIZE - OFF : SPAN ))
    [ $LEN -gt 0 ] && { fetch_range "$SRC" "$PART" $OFF $LEN & pids+=($!); }
  done
  ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done
  [ $ok = 1 ] || { log "FAILED $NAME"; exit 1; }
  DT=$(( $(date +%s) - T0 )); log "GOT $NAME $SIZE bytes in ${DT}s ($(( SIZE / 1000000 / (DT > 0 ? DT : 1) )) MB/s)"
  GOT=$(sha256sum "$PART" | cut -d' ' -f1)
  if [ -z "$EXPECT" ] || [ "$GOT" = "$EXPECT" ]; then
    mv "$PART" "$OUT"
    # the jobs' `<file>.sha256` sidecar (digest size mtime_ns ino, colab/milestone.py), so nothing hashes it again
    python3 -c "import os,sys;s=os.stat(sys.argv[1]);open(sys.argv[1]+'.sha256','w').write(f'{sys.argv[2]} {s.st_size} {s.st_mtime_ns} {s.st_ino}\\n')" "$OUT" "$GOT"
    log "VERIFIED $NAME $GOT expect=${EXPECT:-none}"
  else
    log "MISMATCH $NAME $GOT != $EXPECT"; exit 2
  fi
done
log "ALL DONE"
'''


def colab_exec(session: str, code: str, timeout: int = 180) -> str:
    if session.startswith("gcp:"):  # a Google Cloud VM from colab/gcp.py: same code, run as root over SSH
        sys.path.insert(0, str(ROOT / "colab"))
        import gcp
        return gcp.vm_exec(session[4:], code, timeout=timeout)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        p = Path(tf.name)
    try:
        # stdin closed: colab.exe hung until the timeout when it inherited a non-interactive shell's stdin (2026-12-06)
        r = subprocess.run([str(COLAB_EXE), "exec", "-s", session, "--timeout", str(timeout), "-f", str(p)],
                           capture_output=True, text=True, timeout=timeout + 60, stdin=subprocess.DEVNULL)
    finally:
        p.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(f"colab exec failed ({r.returncode}): {r.stdout}\n{r.stderr}")
    return r.stdout


def ssh(cmd: str, stdin: str | None = None, timeout: int = 120) -> str:
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=20", VPS_HOST, cmd], input=stdin,
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"ssh {VPS_HOST} failed ({r.returncode}): {r.stderr.strip()}")
    return r.stdout


def serve(session: str) -> dict:
    code = (f"SERVER_SRC = {RANGE_SERVER!r}\nROOT = {SERVE_ROOT!r}\nPORT = {PORT}\n") + VM_START
    out = colab_exec(session, code)
    line = next((ln for ln in out.splitlines() if ln.startswith("RELAY ")), None)
    if line is None:
        raise RuntimeError(f"relay did not start: {out}")
    return json.loads(line[len("RELAY "):])


def file_url(st: dict, remote: str) -> str:
    rel = PurePosixPath(remote).as_posix()
    if not rel.startswith(SERVE_ROOT + "/"):
        raise ValueError(f"{remote} is outside {SERVE_ROOT}")
    return f"{st['url']}/{st['token']}/{rel[len(SERVE_ROOT) + 1:]}"


def pull(session: str, remotes: list[str], dest: str, parts: int) -> None:
    st = serve(session)
    ssh(f"mkdir -p {dest} && cat > {VPS_FETCHER}", stdin=FETCHER)
    # Small sidecars first (synchronously), so each big shard can be checked against its package.json.
    big = [r for r in remotes if r.endswith(".gguf")]
    small = [r for r in remotes if not r.endswith(".gguf")]
    for r in small:
        name = PurePosixPath(r).name
        ssh(f"cd {dest} && python3 {VPS_FETCHER} '{file_url(st, r)}' '{dest}/{name}' 1", timeout=600)
        print(f"[relay] {name} -> {VPS_HOST}:{dest}", flush=True)
    for r in big:
        name = PurePosixPath(r).name
        pkg = f"{dest}/{name}.package.json"
        expect = ssh(f"test -f {pkg} && python3 -c \"import json;print(json.load(open('{pkg}'))['shard1']['sha256'])\" || true").strip()
        ssh(f"cd {dest} && nohup python3 {VPS_FETCHER} '{file_url(st, r)}' '{dest}/{name}' {parts} {expect} "
            f"> {dest}/{name}.nohup 2>&1 < /dev/null &")
        print(f"[relay] started {name} -> {VPS_HOST}:{dest} (sha256 check: {expect[:12] or 'none'})", flush=True)


PUSH_KEY_TAG = "colab-relay-push"


def vps_address() -> str:
    cfg = subprocess.run(["ssh", "-G", VPS_HOST], capture_output=True, text=True, check=True).stdout.splitlines()
    kv = dict(ln.split(" ", 1) for ln in cfg if " " in ln)
    return f"{kv['user']}@{kv['hostname']}"


def push(session: str, remotes: list[str], dest: str, parts: int) -> None:
    """VM -> VPS over SSH. Quick tunnels measured ~50 KB/s per connection on a 29 GB shard; this ran ~30 MB/s."""
    vm_key(session)
    ordered = [r for r in remotes if not r.endswith(".gguf")] + [r for r in remotes if r.endswith(".gguf")]
    args = " ".join(f"'{r}'" for r in ordered)
    code = (f"open('/content/relay/push.sh', 'w').write({VM_PUSH!r})\n"
            "import subprocess\n"
            f"subprocess.Popen(['bash', '-c', \"VPS={vps_address()} DEST={dest} PARTS={parts} "
            f"nohup bash /content/relay/push.sh {args} >> /content/relay/push.log 2>&1\"], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
            "print('PUSH started')\n")
    print(colab_exec(session, code).strip())
    print(f"[relay] pushing {len(ordered)} files -> {VPS_HOST}:{dest} ({parts} streams); log /content/relay/push.log", flush=True)


def vm_key(session: str) -> None:
    """A per-VM ed25519 key the VPS accepts (`restrict`: no pty/forwarding) until `stop` removes it."""
    out = colab_exec(session, (
        "import os, subprocess\nos.makedirs('/content/relay', exist_ok=True)\n"
        "k = '/content/relay/push_key'\n"
        f"os.path.exists(k) or subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-C','{PUSH_KEY_TAG}','-f',k], check=True)\n"
        "print('PUB', open(k + '.pub').read().strip())\n"))
    pub = next(ln[4:] for ln in out.splitlines() if ln.startswith("PUB "))
    ssh(f"grep -qF '{pub}' ~/.ssh/authorized_keys || echo 'restrict {pub}' >> ~/.ssh/authorized_keys")


def fetch(session: str, remotes: list[str], dest: str, parts: int) -> None:
    """VPS -> VM over SSH, sha256-checked against the VPS's `.verified` or the shard's `.package.json`."""
    vm_key(session)
    args = " ".join(f"'{r}'" for r in remotes)
    code = (f"open('/content/relay/fetch.sh', 'w').write({VM_FETCH!r})\n"
            "import subprocess\n"
            f"subprocess.Popen(['bash', '-c', \"VPS={vps_address()} DEST={dest} PARTS={parts} "
            f"nohup bash /content/relay/fetch.sh {args} >> /content/relay/fetch.log 2>&1\"], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
            "print('FETCH started')\n")
    print(colab_exec(session, code).strip())
    print(f"[relay] fetching {len(remotes)} files {VPS_HOST} -> {session}:{dest} ({parts} streams); log /content/relay/fetch.log", flush=True)


def fetch_status(session: str) -> None:
    print(colab_exec(session, "import subprocess\nprint(subprocess.run('tail -n 15 /content/relay/fetch.log; "
                              "pgrep -fc relay/fetch.sh', shell=True, capture_output=True, text=True).stdout)"))


def push_status(session: str) -> None:
    print(colab_exec(session, "import subprocess\nprint(subprocess.run('tail -n 15 /content/relay/push.log; "
                              "pgrep -fc relay/push.sh', shell=True, capture_output=True, text=True).stdout)"))


def status(dest: str) -> None:
    print(ssh(f"cd {dest} && for f in *.gguf.log; do echo \"$f: $(tail -n 1 $f)\"; done; ls -la {dest}"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve"); s.add_argument("session")
    p = sub.add_parser("pull"); p.add_argument("session"); p.add_argument("remotes", nargs="+")
    p.add_argument("--dest", required=True); p.add_argument("--parts", type=int, default=8)
    u = sub.add_parser("push"); u.add_argument("session"); u.add_argument("remotes", nargs="+")
    u.add_argument("--dest", required=True); u.add_argument("--parts", type=int, default=4)
    q = sub.add_parser("push-status"); q.add_argument("session")
    f = sub.add_parser("fetch"); f.add_argument("session"); f.add_argument("remotes", nargs="+")
    f.add_argument("--dest", required=True); f.add_argument("--parts", type=int, default=4)
    fs = sub.add_parser("fetch-status"); fs.add_argument("session")
    t = sub.add_parser("status"); t.add_argument("--dest", required=True)
    k = sub.add_parser("stop"); k.add_argument("session")
    a = ap.parse_args()
    if a.cmd == "serve":
        print(json.dumps(serve(a.session), indent=2))
    elif a.cmd == "pull":
        pull(a.session, a.remotes, a.dest, a.parts)
    elif a.cmd == "push":
        push(a.session, a.remotes, a.dest, a.parts)
    elif a.cmd == "push-status":
        push_status(a.session)
    elif a.cmd == "fetch":
        fetch(a.session, a.remotes, a.dest, a.parts)
    elif a.cmd == "fetch-status":
        fetch_status(a.session)
    elif a.cmd == "status":
        status(a.dest)
    else:
        print(colab_exec(a.session, VM_STOP))
        ssh(f"sed -i '/{PUSH_KEY_TAG}/d' ~/.ssh/authorized_keys")
        print(f"[relay] removed {PUSH_KEY_TAG} keys from {VPS_HOST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
