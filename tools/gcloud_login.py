"""Run `gcloud auth login --no-launch-browser` without a terminal.

The sign-in URL lands in the log; the code from Google's auth page is sent to a
localhost port (`python tools/gcloud_login.py send <code>`), so the gcloud
process that holds the PKCE verifier stays alive between the two steps.
"""
import socket
import subprocess
import sys
import threading
from pathlib import Path

GCLOUD = Path.home() / "AppData/Local/Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd"
PORT = 47831
LOG = Path(__file__).resolve().parent.parent / "bench/logs/gcloud_login.log"


def run() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    srv = socket.create_server(("127.0.0.1", PORT))
    proc = subprocess.Popen(
        [str(GCLOUD), "auth", "login", "--no-launch-browser", "--update-adc"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    with LOG.open("w", encoding="utf-8") as log:
        def pump():
            for line in proc.stdout:
                log.write(line)
                log.flush()
        t = threading.Thread(target=pump, daemon=True)
        t.start()
        conn, _ = srv.accept()
        code = conn.recv(4096).decode().strip()
        conn.close()
        proc.stdin.write(code + "\n")
        proc.stdin.flush()
        rc = proc.wait()
        t.join()
        log.write(f"\n[exit {rc}]\n")
    return rc


def send(code: str) -> None:
    with socket.create_connection(("127.0.0.1", PORT)) as s:
        s.sendall(code.encode())


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "send":
        send(sys.argv[2])
    else:
        sys.exit(run())
