// bench/pin_proof.ts - does a client's prompt start saved by the engine (PolyStrata fix/first-chat-read: each new
// auto-pinned start written to --pin-dir after its first chat, pinned from there when the engine starts) give the same
// text, refuse a stale file, and make first chats after a load faster?  Runs inside one rtx3070 lease:
//
//   compute run --need rtx3070 -- bun bench/pin_proof.ts --new <exe> --new-terminal <worktree>/terminal [--parts L,S,T|T2,N]
//
// L (live path, latest's engine and server): chat X read whole x2 (control) vs X taken up at its start from the RAM
//   pin, the conversation cache and in place, after chat Y that shares only the start; drafting off, placement fixed.
// S (same text), 2 reps: an engine that reads the T3 start in its first chat (a fresh pin dir: it saves the start)
//   and one that pins it from that file each answer the first chat and chats A and B that share only the start.
//   Drafting off, placement fixed (poly_bench --pinned's flags, STRATA_GPU_EXPERTS=800): equal text_sha12 per chat.
// T (stale pins; T2 = the build only): S's folder under another launch flag (--threads 11), and under a copy of the
//   engine that differs by one byte: each must log the file as refused ("skipped"), read the start (0 reused) and save it again.
// N (the number, as served): base (latest, no pin dir) and new (pin dir that a T3 and an `opencode run` chat filled)
//   alternate process-cold loads, a T3-shaped then an `opencode run`-shaped 19.6K first chat at ready, --reps times.
// Each part calls bench/reload_first_chat.py; the summary reads its JSON (bench/logs/reload_first_chat/<stamp>-pin*).
// Pin folders: %LOCALAPPDATA%/qwen4/pin-proof/<stamp>/ (outside git), removed at the end.
import { spawnSync } from "node:child_process";
import { appendFileSync, copyFileSync, existsSync, linkSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fork, gate as check } from "./pin_checks";

const P = join(import.meta.dir, "..");
const OUT = join(P, "bench/logs/reload_first_chat");
const WARM = join(P, "bench/fixtures/warm_starts");
const args = process.argv.slice(2);
const opt = (k: string, d = "") => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const BASE = opt("--base", join(P, "research/external/PolyStrata/engine/build/strata-poly.exe"));
const NEW = opt("--new");
const TERM = opt("--new-terminal");
const PARTS = opt("--parts", "S,T,N").split(",");
const REPS = Number(opt("--reps", "2"));
const DRY = args.includes("--dry");   // off the card: reload_first_chat --dry (a stand-in server answering per prompt)
if (!NEW || !TERM) throw new Error("--new <exe> and --new-terminal <terminal dir> are required");
const stamp = new Date().toISOString().replace(/[-:]/g, "").slice(0, 15);
const ROOT = join(process.env.LOCALAPPDATA ?? "C:/Users/Default/AppData/Local", "qwen4/pin-proof", stamp);
const T3 = join(WARM, "t3-opencode.warm-start");
const OC = join(WARM, "opencode-run.warm-start");
// S: a text that repeats run to run (the lone free-running greedy text forks: timed guesses, and experts placed by
// timing between VRAM and the CPU - 7:46 AM, two reads of one build gave 61ec.. and ee70..); poly_bench --pinned's
// --window 1, not --no-draft: server.py drops --no-draft under the config's "drafting": "mtp" (8:04 AM: drafts accepted
// 51 of 59 with it, so that run's text forked)
const DET = "--window 1 --lookup 0 --expert-swaps 0 --cpu-share 0";
const DET_ENV = ["STRATA_GPU_EXPERTS=800"];
const AGAIN = ["Second chat. ", "Another question first: what is 2+2? Then: "];   // chats that share only the start
const TEXT_TOKENS = 96;   // S: the answer's first tokens compared
const log = join(OUT, `${stamp}-pin-proof.log`);
mkdirSync(OUT, { recursive: true });
const say = (m: string) => {
  const line = `[pin_proof ${new Date().toLocaleTimeString("en-US", { timeZone: "America/Detroit" })}] ${m}`;
  console.log(line);
  appendFileSync(log, line + "\n");
};

type Run = { tag: string; file: string; runs: any[] };
const done: Run[] = [];
// one reload_first_chat.py call: one or more process-cold loads, one first chat each
function rfc(tag: string, o: { exe: string; term?: string; start: string; pinDir?: string; extra?: string; keep?: string;
                                runs?: string; maxTokens?: number; second?: number; prefix?: string; again?: string;
                                env?: string[]; hello?: boolean; logprobs?: number; set?: string[] }): any[] {
  const before = new Set(readdirSync(OUT));
  const a = ["bench/reload_first_chat.py", "--binary", o.exe, "--shape", "gw19k", "--start", o.start,
    "--runs", o.runs ?? "2:0", "--max-tokens", String(o.maxTokens ?? 256), "--tag", `pin${tag}`];
  if (o.term) a.push("--terminal", o.term);
  if (o.pinDir) a.push("--pin-dir", o.pinDir);
  if (o.extra) a.push("--extra", o.extra);
  if (o.keep !== undefined) a.push("--keep", o.keep);
  if (o.second) a.push("--second", String(o.second));
  if (o.prefix) a.push("--prefix", o.prefix);
  if (o.again) a.push("--again", o.again);
  if (o.hello) a.push("--hello");
  if (o.logprobs) a.push("--logprobs", String(o.logprobs));
  for (const kv of o.set ?? []) a.push("--set", kv);
  if (DRY) a.push("--dry");
  for (const e of o.env ?? []) a.push("--env", e);
  say(`${tag}: python ${a.join(" ")}`);
  const r = spawnSync("python", a, { cwd: P, stdio: DRY ? "pipe" : "inherit" });
  const file = readdirSync(OUT).find((f) => !before.has(f) && f.endsWith(`-pin${tag}.json`));
  if (r.status !== 0 || !file) throw new Error(`${tag}: reload_first_chat exit ${r.status}, result ${file}`);
  const runs = JSON.parse(readFileSync(join(OUT, file), "utf8")).runs;
  done.push({ tag, file, runs });
  for (const x of runs) say(`${tag}: ${brief(x)}`);
  return runs;
}
const reused = (x: any) => x?.chat?.timings?.cache_n ?? x?.chat?.usage?.prompt_tokens_details?.cached_tokens ?? null;
const lines = (x: any, s: string) => (x?.engine_log ?? []).filter((l: string) => l.includes(s));
function brief(x: any) {
  if (x.error) return `ERROR ${x.error}`;
  const c = x.chat ?? {};
  return `ready ${x.ready_s} s, first reasoning ${c.first_reasoning_s} s, reused ${reused(x)}, text ${c.text_sha12}, ` +
    `pins: ${lines(x, "pin").map((l: string) => l.replace(/^.*strata-poly: /, "")).join(" | ")}`;
}
const files = (d: string) => (existsSync(d) ? readdirSync(d).map((f) => `${f} ${(statSync(join(d, f)).size / 2 ** 20).toFixed(0)} MiB`) : []);
// the engine writes a pin's file on a thread after the chat: the run's stop waits for nothing, so check it landed
const pinFiles = (d: string) => (existsSync(d) ? readdirSync(d).filter((f) => f.endsWith(".bin")) : []);

const verdict: string[] = [];
const L_TOKENS = 32;   // L's greedy tokens a chat (the first one is the first token's top-1)
// --budget-s N: the lease's time.  An arm that would start past N - 50 s is skipped and said so (L's dense arms come last)
const BUDGET_S = Number(opt("--budget-s", "0")), T0 = Date.now();
const late = () => BUDGET_S > 0 && (Date.now() - T0) / 1000 > BUDGET_S - 50;

try {
  if (PARTS.includes("L")) {
    // Lead 8:24 + 8:40: the live path, latest's own engine and server.py (--base, the main checkout's terminal/), no pin
    // dir.  Chats X and A (A = X with AGAIN[1] before its question) each share with chat Y (AGAIN[0]) only the client's
    // start.  Each is asked for one token with its top 20 logprobs.  Read whole (X twice: the control) against taken up
    // at the start's end after Y: from the RAM pin (conversation cache off, a hello between), from the conversation
    // cache (pins off, the same order) and in place (right after Y).  Dense KV (no BasinKV, --max-context 32768) gives
    // the truth: X and A read whole, and restored from the RAM pin.  Same checks as S.
    const chatsOf = (x: any) => [["X", x.again?.[0]], ["A", x.again?.[1]]] as const;
    const live = (tag: string, extra: string, o: any) => {
      if (late()) { verdict.push(`live ${tag}: SKIPPED (past --budget-s ${BUDGET_S} - 50 s)`); return {}; }
      // strata-poly writes no LP lines (only program/generate.cpp does): greedy text is what it can show
      const [x] = rfc(tag, { exe: BASE, start: T3, extra: `${DET} ${extra}`.trim(), env: DET_ENV, keep: "", maxTokens: L_TOKENS,
                             ...o });
      check(tag, x, say);
      // as many answers as chats sent (8:52 AM: each hello and again chat went 14 times and the dry run's "46 answers"
      // said so unread)
      const sent = 1 + (o.hello ? 1 : 0) + (o.again ? o.again.split("|").length : 0);
      const got = lines(x, "strata serve: prompt").length;
      if (got !== sent) throw new Error(`${tag}: the engine answered ${got} chats, ${sent} were sent`);
      return x;
    };
    const DENSE = { set: ["basinkv=false"], denseCtx: "--max-context 32768" };
    const restore = { prefix: AGAIN[0], hello: true, again: `-|${AGAIN[1]}` };
    const rx1 = live("L-readX1", "", {}), rx2 = live("L-readX2", "", {}), ra = live("L-readA", "", { prefix: AGAIN[1] });
    const top = (c: any) => c?.text_sha12 ?? null;
    // against dense KV: the same greedy tokens for all of them, or the token where this state parts from dense's
    const vsD = (c: any, d: any) => (!d?.text_sha12 ? "no dense answer" : top(c) === top(d) ? `same ${L_TOKENS} tokens as dense` : `parts from dense ${fork(d, c)}`);
    if (!rx1.chat?.text_sha12 || !rx1.chat?.answer?.replace("\x00", ""))
      throw new Error(`live control: no answer text (finish ${rx1.chat?.finish}): nothing to compare`);
    const ok0 = top(rx1.chat) === top(rx2.chat);
    verdict.push(`live control (X read x2): ${L_TOKENS}-token text ${ok0 ? `IDENTICAL (${rx1.chat.text_sha12})` : "DIFFERENT " + fork(rx1.chat, rx2.chat)}`);
    if (!ok0) throw new Error("live control failed: two reads of X give different text");
    const read: Record<string, any> = { X: rx1.chat, A: ra.chat };
    const arms: [string, any][] = [
      ["RAM pin", live("L-pin", "--conversation-cache-mib 0", restore)],
      ["conversation cache", live("L-cache", "--pin-cache-mib 0", restore)],
      ["in place", live("L-inplace", "", { prefix: AGAIN[0], again: `-|${AGAIN[1]}` })]];
    // dense KV is the truth for the logits, not for the table: an arm of it that fails is said and left out
    const tryLive = (tag: string, extra: string, o: any) => {
      if (args.includes("--no-dense")) return {};   // --no-dense: L without the dense-KV truth (Lead 8:55 AM)
      try { return live(tag, extra, o); } catch (e) { verdict.push(`live ${tag}: ERROR ${e}`); return {}; } };
    const dense: Record<string, any> = {
      X: tryLive("L-denseX", DENSE.denseCtx, { set: DENSE.set }).chat,
      A: tryLive("L-denseA", DENSE.denseCtx, { set: DENSE.set, prefix: AGAIN[1] }).chat };
    const densePin = tryLive("L-densePin", `${DENSE.denseCtx} --conversation-cache-mib 0`, { set: DENSE.set, ...restore });
    const tally: Record<string, number> = {};
    const row = (arm: string, n: string, c: any) => {
      if (!c) return;   // skipped (--budget-s), said where it was skipped
      // the same chat or nothing (8:31 AM: X was the prefixed Y sent again)
      if (c?.usage?.prompt_tokens !== read[n]?.usage?.prompt_tokens)
        throw new Error(`live ${arm} ${n}: ${c?.usage?.prompt_tokens} prompt tokens, read ${read[n]?.usage?.prompt_tokens}: not the same chat`);
      // a restored arm that read the start again would say SAME and mean nothing; a read that took something up is no read
      if (!(c?.timings?.cache_n >= 1000) || read[n]?.timings?.cache_n !== 0)
        throw new Error(`live ${arm} ${n}: reused ${c?.timings?.cache_n} (read reused ${read[n]?.timings?.cache_n}): not a restored start against a whole read`);
      const same = top(c) === top(read[n]);
      if (same) tally[arm] = (tally[arm] ?? 0) + 1;
      verdict.push(`live ${arm} ${n}: ${same ? "SAME as read" : "DIFFERENT from read " + fork(read[n], c)} (reused ${c?.timings?.cache_n}); ` +
        `vs dense: ${vsD(c, dense[n])}`);
    };
    for (const [arm, x] of arms) for (const [n, c] of chatsOf(x)) row(arm, n, c);
    for (const n of ["X", "A"]) verdict.push(`live read ${n} vs dense: ${vsD(read[n], dense[n])}`);
    for (const [n, c] of chatsOf(densePin)) if (c)
      verdict.push(`live dense restored ${n}: ${top(c) === top(dense[n]) ? "SAME as dense read" : "DIFFERENT from dense read"}; ` +
        `vs dense: ${vsD(c, dense[n])}`);
    verdict.push(`LIVE TABLE: ${arms.map(([a]) => `${a} same as read on ${tally[a] ?? 0} of 2 chats`).join("; ")}`);
  }
  if (PARTS.includes("S")) {
    // Lead 8:14: the run checks itself before it measures.  Order: read engine x2 (the control: two reads of one build
    // must give the same text on every chat), then the file engine x2 against them.  Each engine answers the first chat
    // and chats A and B that share only the start (they go on from its pin).  Any check failing stops S.
    const runs: Record<string, any> = {};
    const one = (tag: string, d: string) => {
      const [x] = rfc(tag, { exe: NEW, term: TERM, start: T3, pinDir: d, extra: DET, env: DET_ENV, keep: "",
                             maxTokens: TEXT_TOKENS, again: AGAIN.join("|") });
      check(tag, x, say);
      return (runs[tag] = x);
    };
    const chats = (x: any) => [x.chat, ...(x.again ?? [])];
    const names = ["first", ...AGAIN.map((_, i) => "AB"[i])];
    const dirs = [1, 2].map((r) => join(ROOT, `text${r}`));
    for (const d of dirs) mkdirSync(d, { recursive: true });
    const reads = dirs.map((d, i) => one(`S${i + 1}-read`, d));
    for (const [i, d] of dirs.entries()) say(`S${i + 1}: pin dir after the read: ${files(d).join(", ") || "empty"}`);
    names.forEach((n, i) => {
      const [a, b] = reads.map((x) => chats(x)[i]);
      const ok = a?.text_sha12 && a.text_sha12 === b?.text_sha12;
      verdict.push(`control (read x2) ${n}: ${a?.text_sha12} / ${b?.text_sha12} -> ${ok ? "SAME" : "DIFFERENT " + fork(a, b)}`);
      if (!ok) throw new Error(`control failed on ${n}: two reads of one build differ, so read vs file cannot be told`);
    });
    const filed = dirs.map((d, i) => one(`S${i + 1}-file`, d));
    let all = true;
    filed.forEach((x, rep) => names.forEach((n, i) => {
      const [r, f] = [chats(reads[rep])[i], chats(x)[i]];
      const ok = r?.text_sha12 === f?.text_sha12;
      all &&= ok;
      verdict.push(`same text S${rep + 1} ${n}: read ${r?.text_sha12} (reused ${r?.timings?.cache_n}) / file ${f?.text_sha12} ` +
        `(reused ${f?.timings?.cache_n}) -> ${ok ? "SAME" : "DIFFERENT " + fork(r, f)}`);
    }));
    verdict.push(all ? "SAME TEXT: the file arm matches the read arm on every chat, both reps" : "FILE ARM FORKS: do not promote");
  }
  if (PARTS.includes("T") || PARTS.includes("T2")) {
    const d = join(ROOT, "text2");
    if (pinFiles(d).length === 0) throw new Error("T needs S's pin dir");
    const out: [string, any][] = [];
    if (PARTS.includes("T"))
      out.push(["another flag", rfc("T1-flags", { exe: NEW, term: TERM, start: T3, pinDir: d, extra: `${DET} --threads 11`,
                                                  env: DET_ENV, keep: "", maxTokens: 32 })[0]]);
    // another build: one byte more (Windows runs it the same), named strata-poly.exe as server.py needs to start it as
    // strata-poly (7:47 AM: strata-poly.pinproof.exe got neither --pin-dir nor BasinKV), its DLLs linked beside it;
    // the flags S's file was made with, so the build is the one difference
    const oddDir = join(dirname(NEW), "pinproof");
    const odd = join(oddDir, "strata-poly.exe");
    mkdirSync(oddDir, { recursive: true });
    for (const f of readdirSync(dirname(NEW)).filter((f) => f.toLowerCase().endsWith(".dll")))
      if (!existsSync(join(oddDir, f))) linkSync(join(dirname(NEW), f), join(oddDir, f));
    copyFileSync(NEW, odd);
    appendFileSync(odd, Buffer.from([0]));
    try {
      out.push(["another build", rfc("T2-build", { exe: odd, term: TERM, start: T3, pinDir: d, extra: DET, env: DET_ENV,
                                                   keep: "", maxTokens: 32 })[0]]);
    } finally {
      rmSync(oddDir, { recursive: true, force: true });
    }
    for (const [n, x] of out)
      verdict.push(`stale (${n}): refused ${lines(x, "skipped").length > 0}, reused ${reused(x)}, saved again ` +
        `${lines(x, "saved to --pin-dir").length > 0}`);
  }
  if (PARTS.includes("N")) {
    const d = join(ROOT, "num");
    mkdirSync(d, { recursive: true });
    // each client's first chat ever.  T3's has a short chat of another client in flight (sent at +2 s, it waits for
    // the read, then decodes beside it and goes on after this one ends): its longest token gap spans the save's copy
    const [fill] = rfc("N0-fill-t3", { exe: NEW, term: TERM, start: T3, pinDir: d, keep: T3, maxTokens: 16, second: 2 });
    verdict.push(`save: ${lines(fill, "auto pin").join(" | ")}; pin written ${fill.pin_save_wait_s} s after the chat; ` +
      `the chat in flight: longest token gap ${fill.second?.max_gap_s} s at ${fill.second?.max_gap_at_s} s ` +
      `(the saving chat ended at ${fill.chat?.wall_s} s, its own gap ${fill.chat?.max_gap_s} s)`);
    rfc("N0-fill-oc", { exe: NEW, term: TERM, start: OC, pinDir: d, keep: T3, maxTokens: 32 });
    say(`N: pin dir: ${files(d).join(", ")}`);
    const rows: Record<string, number[]> = {};
    for (let rep = 1; rep <= REPS; rep++)
      for (const [client, start] of [["t3", T3], ["oc", OC]] as const)
        for (const arm of ["base", "new"] as const) {
          // the server's kept start is T3's on both arms, as the gateway's is (bench/fixtures/warm_starts: same bytes)
          const [x] = rfc(`N${rep}-${arm}-${client}`, arm === "base" ? { exe: BASE, start, keep: T3, maxTokens: 64 }
            : { exe: NEW, term: TERM, start, pinDir: d, keep: T3, maxTokens: 64 });
          (rows[`${arm} ${client}`] ??= []).push(x.chat?.first_reasoning_s, x.ready_s);
          verdict.push(`N${rep} ${arm} ${client}: ready ${x.ready_s} s, first reasoning ${x.chat?.first_reasoning_s} s, ` +
            `reused ${reused(x)}, load->first reasoning ${(x.ready_s + (x.chat?.first_reasoning_s ?? NaN)).toFixed(2)} s`);
        }
  }
} catch (e) {
  verdict.push(`ERROR ${e}`);
} finally {
  say(`pin folders: ${["text1", "text2", "num"].map((x) => files(join(ROOT, x)).join(", ")).join(" | ")}`);
  rmSync(ROOT, { recursive: true, force: true });
  for (const v of verdict) say(v);
  say(`results: ${done.map((r) => r.file).join(" ")}`);
}
process.exit(verdict.some((v) => v.startsWith("ERROR")) ? 1 : 0);
