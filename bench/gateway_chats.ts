// N chats at once through the live gateway (the way OpenCode sends them): per-chat first token, tokens, and total tok/s while all N write.
// usage: bun bench/gateway_chats.ts [--chats 4] [--tokens 300] [--reps 3] [--model qwen4-jonslatest] [--out file.json]
// Live inference only (short prompts, a few hundred tokens): no card lease needed. Exits 1 on any failed chat.
const arg = (name: string, dflt: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};
const BASE = arg("url", "http://127.0.0.1:11435");
const CHATS = Number(arg("chats", "4"));
const TOKENS = Number(arg("tokens", "300"));
const REPS = Number(arg("reps", "3"));
const MODEL = arg("model", "qwen4-jonslatest");
const OUT = arg("out", "");

const TOPICS = [
  "how a heat pump works",
  "why the sky is blue",
  "how a diesel engine differs from a gasoline engine",
  "how GPS finds a position",
  "how a transistor switches",
  "why bread rises",
  "how tides form",
  "how a refrigerator moves heat",
];

type Chat = { first_s: number; done_s: number; tokens: number; stamps: number[]; error?: string };

async function chat(i: number, t0: number): Promise<Chat> {
  const out: Chat = { first_s: -1, done_s: -1, tokens: 0, stamps: [] };
  try {
    const res = await fetch(`${BASE}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: MODEL,
        stream: true,
        max_tokens: TOKENS,
        temperature: 0,
        reasoning_effort: "none",
        messages: [{ role: "user", content: `Explain ${TOPICS[i % TOPICS.length]} in about 400 words.` }],
      }),
    });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
    const dec = new TextDecoder();
    let buf = "";
    for await (const part of res.body as unknown as AsyncIterable<Uint8Array>) {
      buf += dec.decode(part, { stream: true });
      let nl: number;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:") || line === "data: [DONE]") continue;
        const d = JSON.parse(line.slice(5));
        const delta = d.choices?.[0]?.delta ?? {};
        if (delta.content || delta.reasoning_content || delta.reasoning) out.stamps.push((performance.now() - t0) / 1000);
        if (d.usage?.completion_tokens) out.tokens = d.usage.completion_tokens;
      }
    }
    out.first_s = out.stamps[0] ?? -1;
    out.done_s = (performance.now() - t0) / 1000;
    if (!out.tokens) out.tokens = out.stamps.length;
  } catch (e) {
    out.error = String(e).slice(0, 300);
  }
  return out;
}

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
const r2 = (x: number) => Math.round(x * 100) / 100;

const reps: any[] = [];
let failed = false;
for (let rep = 0; rep < REPS; rep++) {
  const peak = { active: 0, busy: 0, queued: 0, slots: 0 };
  let polling = true;
  const poller = (async () => {
    while (polling) {
      try {
        const c = (await (await fetch(`${BASE}/admin/status`)).json()).concurrency;
        peak.active = Math.max(peak.active, c.active_chats);
        peak.queued = Math.max(peak.queued, c.queued_chats);
        peak.busy = Math.max(peak.busy, c.slots.filter((s: any) => s.state !== "idle").length);
        peak.slots = c.max_batch_slots;
      } catch {}
      await Bun.sleep(200);
    }
  })();
  const t0 = performance.now();
  const chats = await Promise.all(Array.from({ length: CHATS }, (_, i) => chat(i, t0)));
  polling = false;
  await poller;
  const wall = (performance.now() - t0) / 1000;
  const ok = chats.filter((c) => !c.error);
  failed ||= ok.length !== CHATS;
  // The window where every chat is writing: from the last chat's first token to the first chat's last token.
  const from = Math.max(...ok.map((c) => c.stamps[0] ?? 0));
  const to = Math.min(...ok.map((c) => c.stamps[c.stamps.length - 1] ?? 0));
  const inWindow = ok.reduce((n, c) => n + c.stamps.filter((s) => s > from && s <= to).length, 0);
  const total = ok.reduce((n, c) => n + c.tokens, 0);
  const row = {
    rep,
    chats: CHATS,
    all_writing_tok_s: to > from ? r2(inWindow / (to - from)) : 0,
    end_to_end_tok_s: r2(total / wall),
    all_done_s: r2(wall),
    first_s: ok.map((c) => r2(c.first_s)),
    done_s: ok.map((c) => r2(c.done_s)),
    tokens: ok.map((c) => c.tokens),
    peak,
    errors: chats.filter((c) => c.error).map((c) => c.error),
  };
  reps.push(row);
  console.log(JSON.stringify(row));
}
const summary = {
  model: MODEL,
  chats: CHATS,
  tokens: TOKENS,
  reps: REPS,
  all_writing_tok_s_median: median(reps.map((r) => r.all_writing_tok_s)),
  end_to_end_tok_s_median: median(reps.map((r) => r.end_to_end_tok_s)),
  all_done_s_median: median(reps.map((r) => r.all_done_s)),
  slowest_first_s_median: median(reps.map((r) => Math.max(...r.first_s))),
  runs: reps,
};
console.log(`[gateway_chats] ${CHATS} chats: all writing ${summary.all_writing_tok_s_median} tok/s, end to end ${summary.end_to_end_tok_s_median} tok/s, all done ${summary.all_done_s_median} s, slowest first token ${summary.slowest_first_s_median} s`);
if (OUT) await Bun.write(OUT, JSON.stringify(summary, null, 1));
process.exit(failed ? 1 : 0);
