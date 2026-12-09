// Unit tests for tools/cpu_kld.ts (GGUF v3 header parser, perplexity/KLD log parser, base64url transport, range copy, zero-leftover cleanup).
import { describe, expect, test } from "bun:test";
import { closeSync, existsSync, mkdtempSync, openSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  copyRangeBetweenFds,
  decodeUrlB64,
  encodeUrlB64,
  parseGgufHeader,
  parsePerplexityLog,
  sanitizeUrlForLog,
  sha256File,
  tensorByteLength,
} from "./cpu_kld.ts";

function buildSyntheticGguf(): Uint8Array {
  const parts: Uint8Array[] = [];
  const pushU32 = (v: number) => {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v, true);
    parts.push(b);
  };
  const pushU64 = (v: number) => {
    const b = new Uint8Array(8);
    new DataView(b.buffer).setBigUint64(0, BigInt(v), true);
    parts.push(b);
  };
  const pushStr = (s: string) => {
    const bytes = new TextEncoder().encode(s);
    pushU64(bytes.length);
    parts.push(bytes);
  };

  pushU32(0x46554747);
  pushU32(3);
  pushU64(2);
  pushU64(2);
  pushStr("general.alignment");
  pushU32(4);
  pushU32(64);
  pushStr("tokenizer.ggml.tokens");
  pushU32(9);
  pushU32(8);
  pushU64(2);
  pushStr("a");
  pushStr("bc");

  pushStr("blk.0.norm.weight");
  pushU32(1);
  pushU64(16);
  pushU32(0);
  pushU64(0);

  pushStr("per_layer_token_embd.weight");
  pushU32(2);
  pushU64(64);
  pushU64(4);
  pushU32(8);
  pushU64(64);

  const total = parts.reduce((acc, p) => acc + p.length, 0);
  const out = new Uint8Array(total + 128);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

describe("cpu_kld", () => {
  test("parseGgufHeader reads alignment, offsets, and tensor byte lengths", () => {
    const hdr = parseGgufHeader(buildSyntheticGguf());
    expect(hdr.version).toBe(3);
    expect(hdr.alignment).toBe(64);
    expect(hdr.dataOffset % 64).toBe(0);
    expect(hdr.tensors[1].name).toBe("per_layer_token_embd.weight");
    expect(hdr.tensors[1].absOffset).toBe(hdr.dataOffset + 64);
    expect(tensorByteLength(hdr.tensors[1].dims, hdr.tensors[1].ggmlType)).toBe((64 / 32) * 34 * 4);
  });

  test("parsePerplexityLog extracts PPL and KLD summary", () => {
    const sample = `
Final estimate: PPL = 2.7195 +/- 0.0312
Mean    KLD: 0.023612 +/- 0.000912
Median  KLD: 0.001120
99.0%   KLD: 0.412345
RMS     Δp : 4.521 +/- 0.165%
Same top p : 95.470 +/- 0.230%
Mean PPL(Q): 2.7412 +/- 0.0315
Mean PPL(base): 2.7195 +/- 0.0312
`;
    const parsed = parsePerplexityLog(sample);
    expect(parsed.pplFinal).toBe(2.7195);
    expect(parsed.meanKld).toBe(0.023612);
    expect(parsed.sameTopPPct).toBe(95.47);
    expect(parsed.pplModel).toBe(2.7412);
    expect(parsed.pplBase).toBe(2.7195);
  });

  test("base64url transport keeps signed URLs shell-safe and sanitizeUrlForLog strips signatures", () => {
    const signed = "https://us.aws.cdn.hf.co/foo/bar.gguf?Expires=1796799079&Signature=abc%2Bdef&Key-Pair-Id=XYZ";
    const enc = encodeUrlB64(signed);
    expect(enc).toMatch(/^[A-Za-z0-9_-]+$/);
    expect(decodeUrlB64(enc)).toBe(signed);
    expect(sanitizeUrlForLog(signed)).toBe("https://us.aws.cdn.hf.co/foo/bar.gguf");
  });

  test("copyRangeBetweenFds and sha256File work cleanly", () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), "cpu-kld-test-"));
    try {
      const src = path.join(dir, "src.bin");
      const dst = path.join(dir, "dst.bin");
      writeFileSync(src, Buffer.from("0123456789ABCDEF"));
      const fd = openSync(dst, "w");
      try {
        copyRangeBetweenFds(src, 4, fd, 2, 6);
      } finally {
        closeSync(fd);
      }
      expect(readFileSync(dst).subarray(2, 8).toString("utf8")).toBe("456789");
      expect(sha256File(src)).toMatch(/^[0-9a-f]{64}$/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
    expect(existsSync(dir)).toBe(false);
  });
});
