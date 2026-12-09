// bench/pin_checks.ts - pin_proof.ts's same-text checks, testable on a saved run (bun bench/pin_checks.ts <run json>):
// gate() refuses a run whose text cannot repeat (drafts offered, placement not fixed), fork() says where two answers part.
import { spawnSync } from "node:child_process";
import { join } from "node:path";

const P = join(import.meta.dir, "..");
// S's own checks on a run: no drafts offered (every serve line without "drafts accepted N of M", M > 0) and placement
// fixed (the engine started with --expert-swaps 0 --cpu-share 0, the same experts in VRAM in every S run, and no VRAM
// guard resizing the cache after the engine said it loaded)
let vramExperts: string | undefined;
export function gate(tag: string, x: any, say: (m: string) => void = console.log) {
  const log: string[] = x?.engine_log ?? [];
  const serve = log.filter((l) => l.includes("strata serve: prompt"));
  const drafted = serve.filter((l) => /drafts accepted \d+ of [1-9]/.test(l));
  const started = log.filter((l) => l.includes("engine started")).join(" ");
  const at = log.findIndex((l) => /loaded in .* routed experts in VRAM/.test(l));
  const loaded = at >= 0 ? log[at].match(/(\d+) of \d+ routed experts/)?.[1] : undefined;
  const moved = at >= 0 ? log.slice(at + 1).filter((l) => l.includes("VRAM pressure guard") || l.includes("the expert cache ")).length : 0;
  vramExperts ??= loaded;
  const bad = [drafted.length ? `drafts offered (${drafted[0].replace(/^.*\), /, "")})` : "",
    !serve.length ? "no serve line" : "",
    !/--expert-swaps 0/.test(started) || !/--cpu-share 0/.test(started) ? "placement flags missing" : "",
    !loaded || loaded !== vramExperts ? `experts in VRAM ${loaded ?? "?"} (the first S run had ${vramExperts})` : "",
    moved ? `the expert cache was resized ${moved} times after the load` : ""].filter(Boolean);
  say(`${tag} checks: ${bad.length ? "FAILED " + bad.join("; ") : `no drafts on ${serve.length} answers, ${loaded} experts in VRAM, not resized`}`);
  if (bad.length) throw new Error(`${tag}: ${bad.join("; ")}`);
}
// where two answers part: the character, the token (Qwen4's tokenizer over the common start) and the text around it
export function fork(a: any, b: any): string {
  const [x, y] = [a?.answer ?? "", b?.answer ?? ""];
  let i = 0;
  while (i < x.length && i < y.length && x[i] === y[i]) i++;
  const tok = spawnSync("python", ["-c", "import sys,tokenizers;t=tokenizers.Tokenizer.from_file(sys.argv[1]);" +
    "print(len(t.encode(sys.stdin.read().replace(chr(0),'')).ids))", join(P, "models/exl3/mazinb-6.0bpw/tokenizer.json")   /* Qwen4's vocabulary, as reload_first_chat reads it */],
    { input: x.slice(0, i), encoding: "utf8" }).stdout?.trim();
  const part = x.slice(0, i).includes("\x00") ? "content" : "thinking";
  return `at char ${i} (~token ${tok} of the answer, in its ${part}): ${JSON.stringify(x.slice(Math.max(0, i - 40), i))} then ` +
    `${JSON.stringify(x.slice(i, i + 30))} vs ${JSON.stringify(y.slice(i, i + 30))}`;
}
if (import.meta.main) {   // a saved reload_first_chat run: what the gate says about it
  const run = JSON.parse(await Bun.file(process.argv[2]).text()).runs[0];
  try {
    gate(process.argv[2], run);
  } catch (e) {
    console.log(`refused: ${e}`);
  }
}
