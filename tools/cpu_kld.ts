// Stateless CPU KLD scoring job through the compute pool: fetches pinned Q8_0 + candidate, builds llama.cpp, scores, returns JSON, leaves 0 B behind.
import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  chmodSync,
  closeSync,
  copyFileSync,
  existsSync,
  linkSync,
  mkdirSync,
  openSync,
  readFileSync,
  readSync,
  renameSync,
  rmSync,
  statfsSync,
  statSync,
  unlinkSync,
  writeFileSync,
  writeSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";

export const PINNED = {
  llamaRepo: "https://github.com/ggml-org/llama.cpp.git",
  llamaCommit: "59b716523f1ba73be12a9f0f51eb4c072b7fa523",
  llamaTargets: ["llama-perplexity", "llama-quantize", "llama-imatrix"] as const,
  corpusBytes: 68_010,
  corpusSha256: "57bd512a0efeb29f65499a0a9f16e8edcc365058a9ea515af9f30217336c4f63",
  ple: {
    bytes: 21_760_487_616,
    sha256: "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
    tensorName: "per_layer_token_embd.weight",
    tensorOffset: 192,
    tensorBytes: 21_760_487_424,
    publicUrl:
      "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
  },
  q8: {
    bytes: 59_078_061_088,
    sha256: "d3ca8df19aa68a98fc632e9772c27b6ce109ba3615a4fe859d4075e507f628d9",
    urls: [
      "https://huggingface.co/dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF/resolve/6a04ed5bc9d472aec0bd130ad5d40d6bc7143d66/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf",
      "https://huggingface.co/SudoLLMaster/Qwen4-35B-A3B-OBLITERATED-GGUF/resolve/d018c410acd8f5dabec6e1e833c4a3430549d59c/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf",
    ] as const,
  },
};

export interface CandidatePreset {
  label: string;
  hfRepo: string;
  hfRev: string;
  hfFile: string;
  shard1Name: string;
  shard2Name: string;
  bytes: number;
  sha256: string;
  privateRepo: boolean;
}

export const CANDIDATES: Record<string, CandidatePreset> = {
  "DP-Q6Q8-29G": {
    label: "DP-Q6Q8-29G",
    hfRepo: "Noisemaker11/Qwen4-35B-A3B-OBLITERATED-PolyStrata-GGUF",
    hfRev: "a8dee7d77f",
    hfFile: "DP-Q6Q8-29G/Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-00001-of-00002.gguf",
    shard1Name: "Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-00001-of-00002.gguf",
    shard2Name: "Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-00002-of-00002.gguf",
    bytes: 31_534_440_608,
    sha256: "116ed2253f63429b1758ad4461dd21ca7268d181b39771dc759fad4ce1c518b6",
    privateRepo: true,
  },
  "UD-IQ4_XS-Q8PLE": {
    label: "UD-IQ4_XS-Q8PLE",
    hfRepo: "Noisemaker11/Qwen4-35B-A3B-OBLITERATED-PolyStrata-GGUF",
    hfRev: "a8dee7d77f",
    hfFile: "UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf",
    shard1Name: "Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf",
    shard2Name: "Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00002-of-00002.gguf",
    bytes: 20_516_283_072,
    sha256: "eb26c602aeb8bc88f0092f5409366cf023492c4c7db3ed98fcd81e1ad8ce26d4",
    privateRepo: true,
  },
};

export interface GgufTensorInfo {
  name: string;
  dims: number[];
  ggmlType: number;
  relOffset: number;
  absOffset: number;
}

export interface GgufHeader {
  version: number;
  tensorCount: number;
  kvCount: number;
  alignment: number;
  dataOffset: number;
  tensors: GgufTensorInfo[];
}

const SCALAR_SIZES: Record<number, number> = {
  0: 1,
  1: 1,
  2: 2,
  3: 2,
  4: 4,
  5: 4,
  6: 4,
  7: 1,
  10: 8,
  11: 8,
  12: 8,
};

const GGML_BLOCK_SPEC: Record<number, [number, number]> = {
  0: [1, 4], // F32
  1: [1, 2], // F16
  2: [32, 18], // Q4_0
  3: [32, 20], // Q4_1
  6: [32, 22], // Q5_0
  7: [32, 24], // Q5_1
  8: [32, 34], // Q8_0
  9: [32, 36], // Q8_1
  10: [256, 84], // Q2_K
  11: [256, 110], // Q3_K
  12: [256, 144], // Q4_K
  13: [256, 176], // Q5_K
  14: [256, 210], // Q6_K
  15: [256, 292], // Q8_K
  23: [256, 136], // IQ4_XS
  30: [1, 2], // BF16
};

export function tensorByteLength(dims: number[], ggmlType: number): number {
  const spec = GGML_BLOCK_SPEC[ggmlType];
  if (!spec) throw new Error(`Unsupported GGML type id ${ggmlType}`);
  const [blockElems, blockBytes] = spec;
  const ne0 = dims[0] ?? 1;
  const rows = dims.slice(1).reduce((a, b) => a * b, 1);
  if (ne0 % blockElems !== 0) {
    throw new Error(`Dimension ne0=${ne0} not divisible by block size ${blockElems} for type ${ggmlType}`);
  }
  return (ne0 / blockElems) * blockBytes * rows;
}

/** Parses a little-endian GGUF v2/v3 header from a buffer holding metadata + tensor descriptors. */
export function parseGgufHeader(buf: Uint8Array): GgufHeader {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const dec = new TextDecoder();
  let off = 0;

  const ensure = (n: number) => {
    if (off + n > buf.byteLength) {
      throw new RangeError(`GGUF header truncated at offset ${off} (need ${n}, have ${buf.byteLength})`);
    }
  };
  const readU32 = () => {
    ensure(4);
    const v = view.getUint32(off, true);
    off += 4;
    return v;
  };
  const readU64 = () => {
    ensure(8);
    const v = view.getBigUint64(off, true);
    off += 8;
    return Number(v);
  };
  const readStr = () => {
    const len = readU64();
    ensure(len);
    const s = dec.decode(buf.subarray(off, off + len));
    off += len;
    return s;
  };
  const skipValue = (vtype: number) => {
    if (vtype === 8) {
      const len = readU64();
      ensure(len);
      off += len;
      return;
    }
    if (vtype === 9) {
      const etype = readU32();
      const count = readU64();
      const scalar = SCALAR_SIZES[etype];
      if (scalar !== undefined) {
        ensure(scalar * count);
        off += scalar * count;
      } else {
        for (let i = 0; i < count; i++) skipValue(etype);
      }
      return;
    }
    const sz = SCALAR_SIZES[vtype];
    if (sz === undefined) throw new Error(`Unknown GGUF value type ${vtype} at offset ${off}`);
    ensure(sz);
    off += sz;
  };

  const magic = readU32();
  if (magic !== 0x46554747) throw new Error(`Invalid GGUF magic 0x${magic.toString(16)}`);
  const version = readU32();
  if (version !== 2 && version !== 3) throw new Error(`Unsupported GGUF version ${version}`);
  const tensorCount = readU64();
  const kvCount = readU64();

  let alignment = 32;
  for (let i = 0; i < kvCount; i++) {
    const key = readStr();
    const vtype = readU32();
    if (key === "general.alignment" && vtype === 4) {
      alignment = readU32();
    } else {
      skipValue(vtype);
    }
  }

  const rawTensors: { name: string; dims: number[]; ggmlType: number; relOffset: number }[] = [];
  for (let i = 0; i < tensorCount; i++) {
    const name = readStr();
    const nDims = readU32();
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) dims.push(readU64());
    const ggmlType = readU32();
    const relOffset = readU64();
    rawTensors.push({ name, dims, ggmlType, relOffset });
  }

  const pad = off % alignment;
  const dataOffset = pad === 0 ? off : off + (alignment - pad);
  const tensors: GgufTensorInfo[] = rawTensors.map((t) => ({
    ...t,
    absOffset: dataOffset + t.relOffset,
  }));
  return { version, tensorCount, kvCount, alignment, dataOffset, tensors };
}

export interface KldSummary {
  pplFinal?: number;
  pplFinalErr?: number;
  meanKld?: number;
  meanKldErr?: number;
  medianKld?: number;
  p99Kld?: number;
  rmsDpPct?: number;
  rmsDpErrPct?: number;
  sameTopPPct?: number;
  sameTopPErrPct?: number;
  pplModel?: number;
  pplBase?: number;
}

export function parsePerplexityLog(text: string): KldSummary {
  const out: KldSummary = {};
  const pm = "(?:±|\\+/-)";
  for (const line of text.split(/\r?\n/)) {
    let m = line.match(new RegExp(`Final\\s+estimate:\\s*PPL\\s*=\\s*([\\d.]+)\\s*${pm}\\s*([\\d.]+)`));
    if (m) {
      out.pplFinal = Number(m[1]);
      out.pplFinalErr = Number(m[2]);
    }
    m = line.match(new RegExp(`Mean\\s+KLD\\s*:\\s*([+-]?[\\d.]+)\\s*${pm}\\s*([\\d.]+)`));
    if (m) {
      out.meanKld = Number(m[1]);
      out.meanKldErr = Number(m[2]);
    }
    m = line.match(/Median\s+KLD\s*:\s*([+-]?[\d.]+)/);
    if (m) out.medianKld = Number(m[1]);
    m = line.match(/99\.0%\s+KLD\s*:\s*([+-]?[\d.]+)/);
    if (m) out.p99Kld = Number(m[1]);
    m = line.match(new RegExp(`RMS\\s+(?:Δp|delta\\s*p|dp|[^\\s:]+p)\\s*:\\s*([\\d.]+)%?\\s*${pm}\\s*([\\d.]+)\\s*%`));
    if (m) {
      out.rmsDpPct = Number(m[1]);
      out.rmsDpErrPct = Number(m[2]);
    }
    m = line.match(new RegExp(`Same\\s+top\\s+p\\s*:\\s*([\\d.]+)%?\\s*${pm}\\s*([\\d.]+)\\s*%`));
    if (m) {
      out.sameTopPPct = Number(m[1]);
      out.sameTopPErrPct = Number(m[2]);
    }
    m = line.match(/Mean\s+PPL\(Q\)\s*:\s*([\d.]+)/);
    if (m) out.pplModel = Number(m[1]);
    m = line.match(/Mean\s+PPL\(base\)\s*:\s*([\d.]+)/);
    if (m) out.pplBase = Number(m[1]);
  }
  return out;
}

export function encodeUrlB64(url: string): string {
  return Buffer.from(url, "utf8").toString("base64url");
}

export function decodeUrlB64(b64: string): string {
  return Buffer.from(b64, "base64url").toString("utf8");
}

export function sanitizeUrlForLog(url: string): string {
  try {
    const u = new URL(url);
    return `${u.origin}${u.pathname}`;
  } catch {
    return "(url)";
  }
}

function log(msg: string) {
  const ts = new Date().toISOString().slice(11, 19);
  console.log(`[cpu_kld ${ts}] ${msg}`);
}

function freeGib(dir: string): number {
  const st = statfsSync(dir);
  return Number(((Number(st.bavail) * Number(st.bsize)) / 2 ** 30).toFixed(2));
}

export function sha256File(filePath: string): string {
  const h = createHash("sha256");
  const fd = openSync(filePath, "r");
  const chunk = Buffer.allocUnsafe(16 * 1024 * 1024);
  try {
    while (true) {
      const n = readSync(fd, chunk, 0, chunk.length, null);
      if (n <= 0) break;
      h.update(n === chunk.length ? chunk : chunk.subarray(0, n));
    }
  } finally {
    closeSync(fd);
  }
  return h.digest("hex");
}

export function copyRangeBetweenFds(srcPath: string, srcOffset: number, dstFd: number, dstOffset: number, length: number) {
  const srcFd = openSync(srcPath, "r");
  const buf = Buffer.allocUnsafe(16 * 1024 * 1024);
  let remaining = length;
  let rOff = srcOffset;
  let wOff = dstOffset;
  try {
    while (remaining > 0) {
      const want = Math.min(buf.length, remaining);
      const n = readSync(srcFd, buf, 0, want, rOff);
      if (n <= 0) throw new Error(`Unexpected EOF reading ${srcPath} at ${rOff} (${remaining} B left)`);
      writeSync(dstFd, buf, 0, n, wOff);
      rOff += n;
      wOff += n;
      remaining -= n;
    }
  } finally {
    closeSync(srcFd);
  }
}

function runSync(argv: string[], opts: { cwd?: string } = {}) {
  const res = spawnSync(argv[0], argv.slice(1), { cwd: opts.cwd, stdio: "inherit", encoding: "utf8" });
  if (res.error) throw res.error;
  if (res.status !== 0) throw new Error(`Command failed (exit ${res.status}): ${argv.join(" ")}`);
}

function runTee(argv: string[]): Promise<{ code: number; output: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(argv[0], argv.slice(1), { stdio: ["ignore", "pipe", "pipe"] });
    const chunks: string[] = [];
    const onData = (buf: Buffer, dest: NodeJS.WriteStream) => {
      const s = buf.toString("utf8");
      chunks.push(s);
      dest.write(s);
    };
    child.stdout.on("data", (b: Buffer) => onData(b, process.stdout));
    child.stderr.on("data", (b: Buffer) => onData(b, process.stderr));
    child.on("error", reject);
    child.on("close", (code) => resolve({ code: code ?? 1, output: chunks.join("") }));
  });
}

function curlBaseArgs(url: string, rateLimit: string): string[] {
  return [
    "curl",
    "-fLsS",
    "--retry",
    "8",
    "--retry-all-errors",
    "--retry-delay",
    "4",
    "--connect-timeout",
    "20",
    "--speed-limit",
    "100000",
    "--speed-time",
    "60",
    "--limit-rate",
    rateLimit,
    url,
  ];
}

function runCurlToFile(url: string, dst: string, wantBytes: number, rateLimit: string): Promise<number> {
  return new Promise((resolve, reject) => {
    const t0 = Date.now();
    const startHave = existsSync(dst) ? statSync(dst).size : 0;
    const args = curlBaseArgs(url, rateLimit);
    args.splice(1, 0, "-C", "-", "-o", dst);
    const child = spawn(args[0], args.slice(1), { stdio: ["ignore", "inherit", "inherit"] });
    const timer = setInterval(() => {
      const cur = existsSync(dst) ? statSync(dst).size : 0;
      const dt = Math.max(0.1, (Date.now() - t0) / 1000);
      const mbps = (cur - startHave) / 1e6 / dt;
      const pct = wantBytes > 0 ? ((cur / wantBytes) * 100).toFixed(1) : "?";
      log(`  download ${path.basename(dst)}: ${(cur / 2 ** 30).toFixed(2)} / ${(wantBytes / 2 ** 30).toFixed(2)} GiB (${pct}%, ${mbps.toFixed(1)} MB/s)`);
    }, 30_000);
    child.on("error", (err) => {
      clearInterval(timer);
      reject(err);
    });
    child.on("close", (code) => {
      clearInterval(timer);
      resolve(code ?? 1);
    });
  });
}

async function downloadVerified(urls: readonly string[], dst: string, wantBytes: number, wantSha: string, rateLimit: string): Promise<number> {
  mkdirSync(path.dirname(dst), { recursive: true });
  const part = `${dst}.part`;
  const t0 = Date.now();
  let lastErr: unknown;
  for (const url of urls) {
    try {
      log(`Downloading ${(wantBytes / 2 ** 30).toFixed(2)} GiB -> ${path.basename(dst)} from ${sanitizeUrlForLog(url)} (cap ${rateLimit}/s)`);
      const rc = await runCurlToFile(url, part, wantBytes, rateLimit);
      if (rc !== 0) throw new Error(`curl exited ${rc}`);
      const sz = statSync(part).size;
      if (sz !== wantBytes) throw new Error(`Size mismatch: got ${sz}, expected ${wantBytes}`);
      log(`Hashing ${path.basename(dst)}...`);
      const got = sha256File(part);
      if (got !== wantSha) {
        unlinkSync(part);
        throw new Error(`SHA-256 mismatch: got ${got}, expected ${wantSha}`);
      }
      renameSync(part, dst);
      const sec = (Date.now() - t0) / 1000;
      log(`Verified ${path.basename(dst)} in ${sec.toFixed(1)}s (sha ${got.slice(0, 12)})`);
      return sec;
    } catch (e) {
      lastErr = e;
      log(`Source failed (${sanitizeUrlForLog(url)}): ${(e as Error).message}`);
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

/**
 * Streams byte range [start, endInclusive] from `url` straight into `dstFd` at `dstOffset`,
 * resuming automatically on transient disconnects with 0 extra temp disk.
 */
async function streamRangeIntoFd(
  url: string,
  start: number,
  endInclusive: number,
  dstFd: number,
  dstOffset: number,
  rateLimit: string,
  label: string,
) {
  const wantLen = endInclusive - start + 1;
  let written = 0;
  const maxAttempts = 20;
  const t0 = Date.now();
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    if (written === wantLen) return;
    const rangeStart = start + written;
    const args = curlBaseArgs(url, rateLimit);
    args.splice(1, 0, "-r", `${rangeStart}-${endInclusive}`);
    const attemptStart = written;
    const attemptT0 = Date.now();
    const rc = await new Promise<number>((resolve, reject) => {
      const child = spawn(args[0], args.slice(1), { stdio: ["ignore", "pipe", "inherit"] });
      const timer =
        wantLen >= 100 * 1024 * 1024
          ? setInterval(() => {
              const dt = Math.max(0.1, (Date.now() - attemptT0) / 1000);
              const mbps = (written - attemptStart) / 1e6 / dt;
              const pct = ((written / wantLen) * 100).toFixed(1);
              log(`  stream ${label}: ${(written / 2 ** 30).toFixed(2)} / ${(wantLen / 2 ** 30).toFixed(2)} GiB (${pct}%, ${mbps.toFixed(1)} MB/s)`);
            }, 30_000)
          : null;
      child.stdout.on("data", (chunk: Buffer) => {
        const take = Math.min(chunk.length, wantLen - written);
        if (take > 0) {
          writeSync(dstFd, chunk, 0, take, dstOffset + written);
          written += take;
        }
      });
      child.on("error", (err) => {
        if (timer) clearInterval(timer);
        reject(err);
      });
      child.on("close", (code) => {
        if (timer) clearInterval(timer);
        resolve(code ?? 1);
      });
    });
    if (written === wantLen) {
      if (wantLen >= 100 * 1024 * 1024) {
        log(`  stream ${label} done: ${(wantLen / 2 ** 30).toFixed(2)} GiB in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
      }
      return;
    }
    if (attempt === maxAttempts) {
      throw new Error(`Range ${label} incomplete (${written}/${wantLen} B, curl exit ${rc})`);
    }
    log(`  stream ${label}: ${written}/${wantLen} B after attempt ${attempt}, resuming...`);
  }
}

/** Resolves a private Hugging Face resolve URL into a short-lived signed CDN URL locally (keeps HF_TOKEN off remote nodes). */
async function resolveSignedHfUrl(hfUrl: string, token: string): Promise<string> {
  const res = await fetch(hfUrl, {
    method: "HEAD",
    headers: { Authorization: `Bearer ${token}` },
    redirect: "manual",
  });
  if (res.status >= 300 && res.status < 400) {
    const loc = res.headers.get("location");
    if (!loc) throw new Error(`HF redirect missing Location header for ${hfUrl}`);
    return new URL(loc, hfUrl).toString();
  }
  if (res.ok) return hfUrl;
  throw new Error(`HF HEAD failed (${res.status}) for ${hfUrl}`);
}

function readLocalHfToken(): string | null {
  if (process.env.HF_TOKEN?.trim()) return process.env.HF_TOKEN.trim();
  const p = path.join(os.homedir(), ".cache", "huggingface", "token");
  if (existsSync(p)) {
    const tok = readFileSync(p, "utf8").trim();
    if (tok) return tok;
  }
  return null;
}

// ---------- Worker stages (ephemeral inside compute job dir) ----------

function buildLlama(workDir: string, threads: number): { binDir: string; perplexityPath: string; perplexityBytes: number; sec: number } {
  const t0 = Date.now();
  const srcDir = path.join(workDir, "llama-src");
  const bldDir = path.join(workDir, "llama-bld");
  const binDir = path.join(workDir, "bin");
  mkdirSync(srcDir, { recursive: true });
  mkdirSync(binDir, { recursive: true });

  try {
    log(`Cloning llama.cpp @ ${PINNED.llamaCommit.slice(0, 9)}...`);
    runSync(["git", "init", "-q", srcDir]);
    runSync(["git", "-C", srcDir, "remote", "add", "origin", PINNED.llamaRepo]);
    runSync(["git", "-C", srcDir, "fetch", "--depth", "1", "origin", PINNED.llamaCommit]);
    runSync(["git", "-C", srcDir, "checkout", "-q", "FETCH_HEAD"]);

    log(`Building CPU-only Release (${threads} threads)...`);
    runSync([
      "cmake",
      "-S",
      srcDir,
      "-B",
      bldDir,
      "-G",
      "Ninja",
      "-DCMAKE_BUILD_TYPE=Release",
      "-DBUILD_SHARED_LIBS=OFF",
      "-DGGML_NATIVE=ON",
      "-DLLAMA_CURL=OFF",
      "-DLLAMA_BUILD_TESTS=OFF",
      "-DLLAMA_BUILD_EXAMPLES=OFF",
      "-DLLAMA_BUILD_SERVER=OFF",
      "-DLLAMA_BUILD_TOOLS=ON",
    ]);
    runSync(["cmake", "--build", bldDir, "--target", ...PINNED.llamaTargets, "-j", String(threads)]);

    for (const target of PINNED.llamaTargets) {
      const dst = path.join(binDir, target);
      copyFileSync(path.join(bldDir, "bin", target), dst);
      chmodSync(dst, 0o755);
    }
    const perplexityPath = path.join(binDir, "llama-perplexity");
    const perplexityBytes = statSync(perplexityPath).size;
    const sec = (Date.now() - t0) / 1000;
    log(`Built llama.cpp in ${sec.toFixed(1)}s (llama-perplexity ${(perplexityBytes / 2 ** 20).toFixed(1)} MiB)`);
    return { binDir, perplexityPath, perplexityBytes, sec };
  } finally {
    rmSync(srcDir, { recursive: true, force: true });
    rmSync(bldDir, { recursive: true, force: true });
  }
}

async function rebuildQ8WithLocalPle(workDir: string, plePath: string, rateLimit: string): Promise<{ q8Path: string; sec: number; sha256: string }> {
  const t0 = Date.now();
  const q8Path = path.join(workDir, "obl_q8_d3ca.gguf");
  const hdrPath = path.join(workDir, "q8_hdr.bin");

  let activeUrl: string = PINNED.q8.urls[0];
  let header: GgufHeader | null = null;
  for (const url of PINNED.q8.urls) {
    try {
      const hfd = openSync(hdrPath, "w");
      try {
        await streamRangeIntoFd(url, 0, 32 * 1024 * 1024 - 1, hfd, 0, rateLimit, "q8-header");
      } finally {
        closeSync(hfd);
      }
      header = parseGgufHeader(readFileSync(hdrPath));
      activeUrl = url;
      break;
    } catch (e) {
      log(`Q8_0 header probe failed on ${sanitizeUrlForLog(url)}: ${(e as Error).message}`);
    }
  }
  rmSync(hdrPath, { force: true });
  if (!header) throw new Error("Failed to fetch/parse pinned Q8_0 header from all mirrors");

  const pleTensor = header.tensors.find((t) => t.name === PINNED.ple.tensorName);
  if (!pleTensor) throw new Error(`Missing ${PINNED.ple.tensorName} in Q8_0 header`);
  const pleStart = pleTensor.absOffset;
  const pleLen = tensorByteLength(pleTensor.dims, pleTensor.ggmlType);
  if (pleLen !== PINNED.ple.tensorBytes) {
    throw new Error(`Q8_0 PLE tensor size mismatch: got ${pleLen}, expected ${PINNED.ple.tensorBytes}`);
  }
  const pleEnd = pleStart + pleLen;
  log(
    `Rebuilding Q8_0 directly (0 temp disk): pre ${(pleStart / 2 ** 30).toFixed(2)} GiB + local PLE ${(pleLen / 2 ** 30).toFixed(2)} GiB + post ${((PINNED.q8.bytes - pleEnd) / 2 ** 30).toFixed(2)} GiB`,
  );

  const part = `${q8Path}.part`;
  const outFd = openSync(part, "w");
  try {
    if (pleStart > 0) {
      await streamRangeIntoFd(activeUrl, 0, pleStart - 1, outFd, 0, rateLimit, "q8-pre-ple");
    }
    const tCopy = Date.now();
    copyRangeBetweenFds(plePath, PINNED.ple.tensorOffset, outFd, pleStart, pleLen);
    log(`  spliced local PLE (${(pleLen / 2 ** 30).toFixed(2)} GiB) in ${((Date.now() - tCopy) / 1000).toFixed(1)}s`);
    if (pleEnd < PINNED.q8.bytes) {
      await streamRangeIntoFd(activeUrl, pleEnd, PINNED.q8.bytes - 1, outFd, pleEnd, rateLimit, "q8-post-ple");
    }
  } finally {
    closeSync(outFd);
  }

  const sz = statSync(part).size;
  if (sz !== PINNED.q8.bytes) throw new Error(`Assembled Q8_0 size ${sz} != ${PINNED.q8.bytes}`);
  log("Hashing assembled Q8_0 (55.02 GiB)...");
  const got = sha256File(part);
  if (got !== PINNED.q8.sha256) {
    unlinkSync(part);
    throw new Error(`Assembled Q8_0 SHA-256 mismatch: got ${got}, expected ${PINNED.q8.sha256}`);
  }
  renameSync(part, q8Path);
  const sec = (Date.now() - t0) / 1000;
  log(`Verified pinned Q8_0 in ${sec.toFixed(1)}s (sha ${got.slice(0, 12)})`);
  return { q8Path, sec, sha256: got };
}

interface WorkerOpts {
  label: string;
  candidateUrl: string;
  candidateShard1Name: string;
  candidateShard2Name: string;
  candidateBytes: number;
  candidateSha256: string;
  baseKldUrl?: string;
  baseKldSha256?: string;
  threads: number;
  rateLimit: string;
  outPath: string;
}

async function runWorker(opts: WorkerOpts) {
  const repoRoot = process.cwd();
  const workDir = path.join(repoRoot, ".cpu_kld_work");
  const corpusPath = path.join(repoRoot, "bench", "kld_corpus.txt");
  const diskBeforeGib = freeGib(repoRoot);
  const jobT0 = Date.now();

  let cleaned = false;
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    try {
      rmSync(workDir, { recursive: true, force: true });
    } catch {}
  };
  const onSignal = (sig: NodeJS.Signals) => {
    log(`Received ${sig}; removing ephemeral ${workDir} before exit...`);
    cleanup();
    process.exit(128);
  };
  process.on("SIGINT", onSignal);
  process.on("SIGTERM", onSignal);
  process.on("SIGHUP", onSignal);

  const timingsSec: Record<string, number> = {};
  let llamaPerplexityBytes = 0;
  let q8Sha256 = PINNED.q8.sha256;
  let kldBaseBytes = 0;
  let kldBaseSha256 = "";
  let baseSummary: KldSummary = {};
  let scoreSummary: KldSummary = {};

  try {
    const needGib = opts.baseKldUrl ? 60 : 120;
    if (diskBeforeGib < needGib) {
      throw new Error(`Insufficient free disk on node (${diskBeforeGib} GiB free < ${needGib} GiB required)`);
    }
    if (!existsSync(corpusPath) || statSync(corpusPath).size !== PINNED.corpusBytes) {
      throw new Error(`Pinned corpus missing or wrong size at ${corpusPath}`);
    }
    if (sha256File(corpusPath) !== PINNED.corpusSha256) {
      throw new Error(`Pinned corpus SHA-256 mismatch at ${corpusPath}`);
    }

    mkdirSync(workDir, { recursive: true });
    log(`Starting stateless CPU KLD job on ${os.hostname()} (${diskBeforeGib} GiB free, ${opts.threads} threads, cap ${opts.rateLimit}/s)`);

    // 1. Build llama.cpp
    const llama = buildLlama(workDir, opts.threads);
    timingsSec.llama_build = Number(llama.sec.toFixed(1));
    llamaPerplexityBytes = llama.perplexityBytes;

    // 2. Download candidate shard 1 FIRST while signed HF URL is fresh (~minute 2 of 60)
    const candDir = path.join(workDir, "candidate");
    const candS1 = path.join(candDir, opts.candidateShard1Name);
    const candS2 = path.join(candDir, opts.candidateShard2Name);
    timingsSec.candidate_download = Number(
      (await downloadVerified([opts.candidateUrl], candS1, opts.candidateBytes, opts.candidateSha256, opts.rateLimit)).toFixed(1),
    );

    // 3. Download shared Q8_0 PLE shard 2 and hardlink into candidate dir
    const plePath = path.join(workDir, "ple-Q8_0-00002-of-00002.gguf");
    timingsSec.ple_download = Number(
      (await downloadVerified([PINNED.ple.publicUrl], plePath, PINNED.ple.bytes, PINNED.ple.sha256, opts.rateLimit)).toFixed(1),
    );
    linkSync(plePath, candS2);

    // 4. Obtain CPU KLD base (either fresh from rebuilt Q8_0 d3ca8df1, or precomputed URL if supplied)
    const kldBasePath = path.join(workDir, "obl_q8_base.kld");
    if (opts.baseKldUrl && opts.baseKldSha256) {
      const tBase = Date.now();
      const rc = await runCurlToFile(opts.baseKldUrl, kldBasePath, 0, opts.rateLimit);
      if (rc !== 0) throw new Error(`Failed downloading --base-kld-url (exit ${rc})`);
      kldBaseBytes = statSync(kldBasePath).size;
      kldBaseSha256 = sha256File(kldBasePath);
      if (kldBaseSha256 !== opts.baseKldSha256) {
        throw new Error(`base-kld SHA-256 mismatch: got ${kldBaseSha256}, expected ${opts.baseKldSha256}`);
      }
      timingsSec.kld_base_download = Number(((Date.now() - tBase) / 1000).toFixed(1));
    } else {
      const q8 = await rebuildQ8WithLocalPle(workDir, plePath, opts.rateLimit);
      timingsSec.q8_rebuild = Number(q8.sec.toFixed(1));
      q8Sha256 = q8.sha256;

      log(`Computing fresh CPU KLD base on ${opts.threads} threads...`);
      const tBase = Date.now();
      const baseCmd = [
        llama.perplexityPath,
        "-m",
        q8.q8Path,
        "-f",
        corpusPath,
        "-c",
        "512",
        "--chunks",
        "32",
        "-t",
        String(opts.threads),
        "-fa",
        "on",
        "-ngl",
        "0",
        "--no-repack",
        "--kl-divergence-base",
        kldBasePath,
      ];
      const baseRes = await runTee(baseCmd);
      if (baseRes.code !== 0) throw new Error(`llama-perplexity base failed (exit ${baseRes.code})`);
      timingsSec.kld_base_compute = Number(((Date.now() - tBase) / 1000).toFixed(1));
      baseSummary = parsePerplexityLog(baseRes.output);
      kldBaseBytes = statSync(kldBasePath).size;
      kldBaseSha256 = sha256File(kldBasePath);
      log(
        `Fresh KLD base done in ${timingsSec.kld_base_compute}s: PPL=${baseSummary.pplFinal} ± ${baseSummary.pplFinalErr}, size=${kldBaseBytes} B, sha=${kldBaseSha256.slice(0, 12)}`,
      );
      // Free 55.02 GiB immediately before scoring
      rmSync(q8.q8Path, { force: true });
    }

    // 5. Score candidate vs KLD base
    log(`Scoring ${opts.label} vs CPU KLD base on ${opts.threads} threads...`);
    const tScore = Date.now();
    const scoreCmd = [
      llama.perplexityPath,
      "-m",
      candS1,
      "-f",
      corpusPath,
      "-c",
      "512",
      "--chunks",
      "32",
      "-t",
      String(opts.threads),
      "-fa",
      "on",
      "-ngl",
      "0",
      "--no-repack",
      "--kl-divergence-base",
      kldBasePath,
      "--kl-divergence",
    ];
    const scoreRes = await runTee(scoreCmd);
    if (scoreRes.code !== 0) throw new Error(`llama-perplexity score failed (exit ${scoreRes.code})`);
    timingsSec.score_compute = Number(((Date.now() - tScore) / 1000).toFixed(1));
    scoreSummary = parsePerplexityLog(scoreRes.output);
    log(
      `Scored ${opts.label} in ${timingsSec.score_compute}s: Same top-p=${scoreSummary.sameTopPPct}% ± ${scoreSummary.sameTopPErrPct}%, Mean KLD=${scoreSummary.meanKld} ± ${scoreSummary.meanKldErr}, Median=${scoreSummary.medianKld}`,
    );
  } finally {
    cleanup();
    process.off("SIGINT", onSignal);
    process.off("SIGTERM", onSignal);
    process.off("SIGHUP", onSignal);
  }

  const diskAfterGib = freeGib(repoRoot);
  const totalSec = Number(((Date.now() - jobT0) / 1000).toFixed(1));
  timingsSec.total = totalSec;

  const result = {
    host: os.hostname(),
    candidate: opts.label,
    candidate_shard1_bytes: opts.candidateBytes,
    candidate_shard1_sha256: opts.candidateSha256,
    q8_bytes: PINNED.q8.bytes,
    q8_sha256: q8Sha256,
    kld_base_bytes: kldBaseBytes,
    kld_base_sha256: kldBaseSha256,
    llama_commit: PINNED.llamaCommit,
    llama_perplexity_bytes: llamaPerplexityBytes,
    threads: opts.threads,
    rate_limit: opts.rateLimit,
    base: baseSummary,
    score: scoreSummary,
    timings_sec: timingsSec,
    timings_min: Object.fromEntries(Object.entries(timingsSec).map(([k, v]) => [k, Number((v / 60).toFixed(2))])),
    disk_free_before_gib: diskBeforeGib,
    disk_free_after_gib: diskAfterGib,
    work_dir_removed: !existsSync(workDir),
    completed_at_utc: new Date().toISOString(),
  };

  mkdirSync(path.dirname(opts.outPath), { recursive: true });
  writeFileSync(opts.outPath, `${JSON.stringify(result, null, 2)}\n`, "utf8");
  log(`Cleanup verified (work_dir_removed=${result.work_dir_removed}, disk ${diskBeforeGib} -> ${diskAfterGib} GiB free). Receipt -> ${opts.outPath}`);
  console.log(JSON.stringify(result, null, 2));
}

// ---------- Outer launcher (invokes `compute run --need cpu`) ----------

async function runLauncher(argv: string[]) {
  let candidateName = "DP-Q6Q8-29G";
  let hfRepo: string | undefined;
  let hfRev: string | undefined;
  let hfFile: string | undefined;
  let bytes: number | undefined;
  let sha256: string | undefined;
  let label: string | undefined;
  let threads = 6;
  let rateLimit = "70M";
  let outRel: string | undefined;
  let baseKldUrl: string | undefined;
  let baseKldSha256: string | undefined;
  let node: string | undefined;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--candidate") candidateName = argv[++i];
    else if (a === "--hf-repo") hfRepo = argv[++i];
    else if (a === "--hf-rev") hfRev = argv[++i];
    else if (a === "--hf-file") hfFile = argv[++i];
    else if (a === "--bytes") bytes = Number(argv[++i]);
    else if (a === "--sha256") sha256 = argv[++i];
    else if (a === "--label") label = argv[++i];
    else if (a === "--threads") threads = Number(argv[++i]);
    else if (a === "--rate-limit") rateLimit = argv[++i];
    else if (a === "--out") outRel = argv[++i];
    else if (a === "--base-kld-url") baseKldUrl = argv[++i];
    else if (a === "--base-kld-sha256") baseKldSha256 = argv[++i];
    else if (a === "--node") node = argv[++i];
    else if (a === "-h" || a === "--help") {
      console.log(
        "Usage: bun tools/cpu_kld.ts [--candidate DP-Q6Q8-29G|UD-IQ4_XS-Q8PLE] [--out bench/logs/cpu_kld/<name>.json] [--threads 6] [--rate-limit 70M] [--base-kld-url URL --base-kld-sha256 SHA]\n" +
          "       bun tools/cpu_kld.ts --hf-repo REPO --hf-rev REV --hf-file FILE --bytes N --sha256 SHA --label NAME",
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown flag: ${a}`);
    }
  }

  let spec: CandidatePreset;
  if (hfRepo && hfRev && hfFile && bytes && sha256) {
    const s1Name = path.basename(hfFile);
    const s2Name = s1Name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf");
    spec = {
      label: label ?? s1Name.replace(/\.gguf$/, ""),
      hfRepo,
      hfRev,
      hfFile,
      shard1Name: s1Name,
      shard2Name: s2Name,
      bytes,
      sha256,
      privateRepo: true,
    };
  } else {
    const preset = CANDIDATES[candidateName];
    if (!preset) throw new Error(`Unknown candidate preset ${candidateName} (known: ${Object.keys(CANDIDATES).join(", ")})`);
    spec = preset;
  }

  const rawHfUrl = `https://huggingface.co/${spec.hfRepo}/resolve/${spec.hfRev}/${spec.hfFile}`;
  let downloadUrl = rawHfUrl;
  if (spec.privateRepo) {
    const tok = readLocalHfToken();
    if (!tok) throw new Error("Missing local HF token (set HF_TOKEN or login with `hf auth login`)");
    log(`Resolving short-lived signed CDN URL locally for ${spec.label} (HF_TOKEN stays on this PC)...`);
    downloadUrl = await resolveSignedHfUrl(rawHfUrl, tok);
  }

  const outPath = outRel ?? `bench/logs/cpu_kld/${spec.label}.json`;
  const workerArgs = [
    "bun",
    "tools/cpu_kld.ts",
    "--worker",
    "--label",
    spec.label,
    "--candidate-url-b64",
    encodeUrlB64(downloadUrl),
    "--shard1-name",
    spec.shard1Name,
    "--shard2-name",
    spec.shard2Name,
    "--bytes",
    String(spec.bytes),
    "--sha256",
    spec.sha256,
    "--threads",
    String(threads),
    "--rate-limit",
    rateLimit,
    "--out",
    outPath,
  ];
  if (baseKldUrl && baseKldSha256) {
    workerArgs.push("--base-kld-url-b64", encodeUrlB64(baseKldUrl), "--base-kld-sha256", baseKldSha256);
  }

  const computeBin = process.platform === "win32" ? "compute.cmd" : "compute";
  const computeArgs = ["run", "--need", "cpu", "--out", outPath];
  if (node) computeArgs.push("--node", node);
  computeArgs.push("--", ...workerArgs);

  log(`Dispatching stateless CPU KLD job via compute pool (out: ${outPath})...`);
  const res = spawnSync(computeBin, computeArgs, { stdio: "inherit", shell: process.platform === "win32" });
  if (res.error) throw res.error;
  process.exit(res.status ?? 1);
}

// ---------- CLI dispatch ----------

if (import.meta.main) {
  const argv = process.argv.slice(2);
  if (argv.includes("--worker")) {
    const get = (flag: string): string => {
      const idx = argv.indexOf(flag);
      if (idx < 0 || idx + 1 >= argv.length) throw new Error(`Worker missing required flag ${flag}`);
      return argv[idx + 1];
    };
    const opt = (flag: string): string | undefined => {
      const idx = argv.indexOf(flag);
      return idx >= 0 && idx + 1 < argv.length ? argv[idx + 1] : undefined;
    };
    const baseB64 = opt("--base-kld-url-b64");
    await runWorker({
      label: get("--label"),
      candidateUrl: decodeUrlB64(get("--candidate-url-b64")),
      candidateShard1Name: get("--shard1-name"),
      candidateShard2Name: get("--shard2-name"),
      candidateBytes: Number(get("--bytes")),
      candidateSha256: get("--sha256"),
      baseKldUrl: baseB64 ? decodeUrlB64(baseB64) : undefined,
      baseKldSha256: opt("--base-kld-sha256"),
      threads: Number(opt("--threads") ?? "6"),
      rateLimit: opt("--rate-limit") ?? "70M",
      outPath: get("--out"),
    });
  } else {
    await runLauncher(argv);
  }
}
