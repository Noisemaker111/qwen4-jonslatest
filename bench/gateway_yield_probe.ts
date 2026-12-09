// Measures a non-urgent yield on the live gateway with a chat in flight, acting as the compute broker would: how long the
// card takes to free, whether the answer in flight finishes, how fast a new chat is refused meanwhile, and card free ->
// model ready after /internal/compute/resume. Run it only while the card is free (no compute rtx3070 lease).
//   bun bench/gateway_yield_probe.ts [--model jonmodel-fast] [--grace-ms 15000] [--max-tokens 700]
// An answer longer than the grace is cut when the grace ends (2026-12-09: freed 18.39 s = 15 s + 3.4 s to stop).
// Note: a yield/resume call tells the gateway the broker is live (its local fallback turns off) until it restarts:
// restart the gateway afterwards (scheduled task `\Qwen4 local gateway`). Writes bench/logs/gateway_yield_probe/<stamp>.json.
import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const BASE = "http://127.0.0.1:11435";
const arg = (name: string, dflt: string) => {
  const i = process.argv.indexOf(name);
  return i > 0 ? process.argv[i + 1] : dflt;
};
const model = arg("--model", "jonmodel-fast");
const graceMs = Number(arg("--grace-ms", "15000"));
const maxTokens = Number(arg("--max-tokens", "700"));
const json = { "Content-Type": "application/json" };
const now = () => performance.now();
const post = (path: string, body: unknown) => fetch(`${BASE}${path}`, { method: "POST", headers: json, body: JSON.stringify(body) });
const health = async () => (await (await fetch(`${BASE}/health`)).json()) as { running: string | null; card: string };

const h0 = await health();
if (!h0.running) throw new Error(`the model is not loaded (card: ${h0.card}); run this in a gap with the model up`);

const t0 = now();
let firstTokenMs = 0, yieldAtMs = 0, endMs = 0, chunks = 0, finish = "", cutAtMs = 0;
let yieldRes: Record<string, unknown> = {}, refusal = { status: 0, ms: 0, message: "" };
let yieldDone: Promise<void> = Promise.resolve();

const chat = await post("/v1/chat/completions", {
  model, stream: true, reasoning_effort: "none", max_tokens: maxTokens,
  messages: [{ role: "user", content: "Write a 500-word story about a lighthouse keeper who repairs radios." }],
});
const reader = chat.body!.getReader();
const dec = new TextDecoder();
for (;;) {
  let done = false, value: Uint8Array | undefined;
  try {
    ({ done, value } = await reader.read());
  } catch {
    cutAtMs = now() - t0; // the gateway stopped the engine with the answer still running
    break;
  }
  if (done || !value) break;
  const text = dec.decode(value);
  for (const line of text.split("\n")) {
    if (!line.startsWith("data: ") || line.includes("[DONE]")) continue;
    try {
      const ev = JSON.parse(line.slice(6));
      const c = ev.choices?.[0];
      if (c?.delta?.content) chunks++;
      if (c?.finish_reason) finish = c.finish_reason;
    } catch {}
  }
  if (chunks > 0 && !firstTokenMs) {
    firstTokenMs = now() - t0;
    yieldAtMs = now() - t0;
    // the broker's call, and a new chat right after it
    yieldDone = (async () => {
      const r = await post("/internal/compute/yield", {
        reason: "job:gateway-yield-probe", summary: "gateway_yield_probe.ts (stand-in tenant)", urgent: false, graceMs,
      });
      yieldRes = { status: r.status, ...(await r.json()), returnedAtMs: Math.round(now() - t0) };
    })();
    await new Promise((r) => setTimeout(r, 300)); // let the park land before the second chat
    const r0 = now();
    const r = await post("/v1/chat/completions", { model, reasoning_effort: "none", messages: [{ role: "user", content: "hi" }] });
    const body = (await r.json()) as { error?: { message?: string } };
    refusal = { status: r.status, ms: Math.round(now() - r0), message: body.error?.message ?? "" };
  }
}
endMs = now() - t0;
await yieldDone;

const freeAt = now();
const resume = await post("/internal/compute/resume", { reason: "card-free", previousHolder: "gateway_yield_probe.ts" });
let readyMs = -1;
for (const deadline = now() + 300_000; now() < deadline; ) {
  const h = await health();
  if (h.running) { readyMs = now() - freeAt; break; }
  await Bun.sleep(250);
}
const out = {
  at: new Date().toISOString(), model, graceMs,
  chat: { status: chat.status, firstTokenMs: Math.round(firstTokenMs), endMs: Math.round(endMs), contentChunks: chunks, finish,
          cutAtMs: Math.round(cutAtMs) || null },
  yield: { sentAtMs: Math.round(yieldAtMs), ...yieldRes },
  newChatDuringGrace: refusal,
  resume: { status: resume.status, cardFreeToReadyMs: Math.round(readyMs) },
};
const dir = resolve(import.meta.dir, "logs/gateway_yield_probe");
mkdirSync(dir, { recursive: true });
writeFileSync(join(dir, `${out.at.replace(/[:.]/g, "-")}.json`), JSON.stringify(out, null, 2));
console.log(JSON.stringify(out, null, 2));
