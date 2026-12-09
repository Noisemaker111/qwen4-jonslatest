// Wait until no pool job holds the RTX 3070 (`compute ps` shows no pc:gpu lease): blocks on the holder's own process
// exit (watch-run wait --pid), never on a timer.  Exit 0 when the card is free; the caller then asks for it again
// with `compute run --need rtx3070`, which may still be refused if another job got there first.
//
//   bun bench/wait_card.ts            # then: compute run --need rtx3070 -- ...
import { spawnSync } from "node:child_process";

function holder(): string | null {
  const ps = spawnSync("compute", ["ps"], { encoding: "utf-8", shell: true }).stdout ?? "";
  const line = ps.split("\n").find((l) => l.includes(" on pc:gpu "));
  if (!line) return null;
  return line.slice(line.lastIndexOf("| ") + 2).trim();   // the holder's command, as compute ps prints it
}

function pidOf(cmd: string): number | null {
  // the newest process whose command line holds the job's command (minus a trailing cut)
  const needle = cmd.replace(/\s+\S*$/, "").slice(0, 60).replace(/'/g, "''");
  const ps = `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine.Contains('${needle}') -and $_.Name -notmatch 'powershell|bash|compute' } | Sort-Object CreationDate -Descending | Select-Object -First 1 -ExpandProperty ProcessId`;
  const out = spawnSync("powershell", ["-NoProfile", "-Command", ps], { encoding: "utf-8" }).stdout?.trim();
  return out ? Number(out) : null;
}

for (let i = 0; i < 1000; i++) {
  const cmd = holder();
  if (!cmd) { console.log("wait_card: the 3070 is free"); process.exit(0); }
  const pid = pidOf(cmd);
  console.log(`wait_card: 3070 held by \`${cmd}\` (pid ${pid ?? "not on this PC"})`);
  if (pid) spawnSync("watch-run", ["wait", "--pid", String(pid), "--stall", "0", "--quiet"], { stdio: "inherit", shell: true });
  else spawnSync("watch-run", ["wait", "--http", "http://127.0.0.1:1/never", "--stall", "60", "--quiet"], { stdio: "ignore", shell: true });
}
process.exit(1);
