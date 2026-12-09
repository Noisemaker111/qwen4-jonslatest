import { formatHostRamGib } from "@/lib/format";
import type { FactsData, PcTelemetry } from "@/lib/schema";

interface Props {
  facts: FactsData;
  pc: PcTelemetry;
}

export function ArchitectureDiagram({ facts, pc }: Props) {
  const liveVram = pc.gpu.vramUsedMib;
  const totalVram = pc.gpu.vramTotalMib ?? facts.hardware.vramGb * 1024;
  const liveRamText = pc.ram ? formatHostRamGib(pc.ram, false) : facts.hardware.ram;

  return (
    <div className="panel p-4 w-full overflow-x-auto">
      <svg
        viewBox="0 0 920 390"
        className="w-full min-w-[700px] h-auto block"
        role="img"
        aria-label="Qwen4-35B-A3B PolyStrata memory hierarchy and forward pass architecture"
      >
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ink-muted)" />
          </marker>
          <marker id="arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent-bright)" />
          </marker>
        </defs>

        {/* Column 1: RTX 3070 8 GB VRAM */}
        <g transform="translate(8, 12)">
          <rect
            x="0"
            y="0"
            width="284"
            height="248"
            rx="8"
            fill="var(--surface-elevated)"
            stroke="var(--rule-strong)"
            strokeWidth="1.25"
          />
          <text x="12" y="21" fontSize="12.5" fontWeight="700" fill="var(--ink)">
            {facts.hardware.gpu}
          </text>
          <text x="272" y="21" textAnchor="end" fontSize="11" fontFamily="var(--mono)" fill="var(--accent-bright)">
            {facts.hardware.vramBwGbs} GB/s
          </text>
          <text x="12" y="37" fontSize="10.5" fontFamily="var(--mono)" fill="var(--ink-muted)">
            Live VRAM: {liveVram !== null ? `${liveVram} / ${totalVram} MiB` : `8,192 MiB (--lazy 0 MiB idle)`}
          </text>

          <rect x="12" y="48" width="260" height="44" rx="5" fill="var(--accent-soft)" stroke="var(--accent)" strokeWidth="1" />
          <text x="20" y="66" fontSize="11.5" fontWeight="600" fill="var(--ink)">
            MoE Hot Expert Cache (~{facts.latest.vramExpertCacheGib.toFixed(1)} GiB)
          </text>
          <text x="20" y="82" fontSize="9.4" fontFamily="var(--mono)" fill="var(--ink-secondary)">
            ~2,152 experts pinned (--expert-profile)
          </text>

          <rect x="12" y="100" width="260" height="40" rx="5" fill="var(--surface-subtle)" stroke="var(--rule-strong)" strokeWidth="1" />
          <text x="20" y="117" fontSize="11.5" fontWeight="600" fill="var(--ink)">
            Dense Weights + Shared Experts (~1.78–2.5 GB)
          </text>
          <text x="20" y="132" fontSize="9.4" fontFamily="var(--mono)" fill="var(--ink-muted)">
            GDN/QSA + Q8_0 output/hc_up + blk.40 MTP
          </text>

          <rect x="12" y="148" width="260" height="40" rx="5" fill="var(--surface-subtle)" stroke="var(--rule-strong)" strokeWidth="1" />
          <text x="20" y="165" fontSize="11.5" fontWeight="600" fill="var(--ink)">
            BasinKV 266,240-tok Slot
          </text>
          <text x="20" y="180" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            4,096 resident · quest · cap 16 · int8
          </text>

          <rect x="12" y="196" width="260" height="40" rx="5" fill="var(--surface-subtle)" stroke="var(--rule-strong)" strokeWidth="1" />
          <text x="20" y="213" fontSize="11.5" fontWeight="600" fill="var(--ink)">
            Compute Scratch &amp; Ping-Pong Staging
          </text>
          <text x="20" y="228" fontSize="9.4" fontFamily="var(--mono)" fill="var(--ink-muted)">
            h_res persistent · 176 MiB reclaimed (P2)
          </text>
        </g>

        {/* Bus connector: PCIe 4.0 */}
        <g transform="translate(292, 68)">
          <line
            x1="4"
            y1="28"
            x2="144"
            y2="28"
            stroke="var(--accent-bright)"
            strokeWidth="2"
            markerStart="url(#arrow-accent)"
            markerEnd="url(#arrow-accent)"
          />
          <text x="74" y="16" textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--mono)" fill="var(--accent-bright)">
            PCIe 4.0 · {facts.hardware.pcieGbsMeasured} GB/s
          </text>
          <text x="74" y="46" textAnchor="middle" fontSize="10.5" fill="var(--ink-secondary)">
            STRATA_FAST_LOAD
          </text>
          <text x="74" y="60" textAnchor="middle" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            2×16 MiB pinned DMA
          </text>

          <line
            x1="4"
            y1="112"
            x2="144"
            y2="112"
            stroke="var(--ink-muted)"
            strokeWidth="1.5"
            strokeDasharray="4 3"
            markerStart="url(#arrow)"
            markerEnd="url(#arrow)"
          />
          <text x="74" y="102" textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--ink)">
            Expert misses + PLE
          </text>
          <text x="74" y="128" textAnchor="middle" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            PINGPONG_STAGE (2-slot)
          </text>
          <text x="74" y="142" textAnchor="middle" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            &lt;160 KB/step PLE gather
          </text>
        </g>

        {/* Column 2: 64 GB DDR4 + Ryzen 9 3900X */}
        <g transform="translate(442, 12)">
          <rect
            x="0"
            y="0"
            width="284"
            height="248"
            rx="8"
            fill="var(--surface-elevated)"
            stroke="var(--rule-strong)"
            strokeWidth="1.25"
          />
          <text x="12" y="21" fontSize="12.5" fontWeight="700" fill="var(--ink)">
            Host RAM + {facts.hardware.cpu.split(" ")[0]} {facts.hardware.cpu.split(" ")[1]} {facts.hardware.cpu.split(" ")[2]}
          </text>
          <text x="272" y="21" textAnchor="end" fontSize="11" fontFamily="var(--mono)" fill="var(--ok)">
            {facts.hardware.ramBwGbs} GB/s
          </text>
          <text x="12" y="37" fontSize="10.5" fontFamily="var(--mono)" fill="var(--ink-muted)">
            Live RAM: {liveRamText}
          </text>

          <rect x="12" y="48" width="260" height="58" rx="5" fill="var(--surface-subtle)" stroke="var(--rule-strong)" strokeWidth="1" />
          <text x="20" y="66" fontSize="11.5" fontWeight="600" fill="var(--ink)">
            Cold Routed Experts (40 × 256)
          </text>
          <text x="20" y="82" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            19.5 GB (IQ4_XS) · 29.4 GB (DP-Q6Q8)
          </text>
          <text x="20" y="96" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            12C/24T AVX2 CPU assist + prefill share
          </text>

          <rect x="12" y="114" width="260" height="58" rx="5" fill="var(--surface-subtle)" stroke="var(--rule-strong)" strokeWidth="1" />
          <text x="20" y="132" fontSize="11.5" fontWeight="600" fill="var(--ink)">
            Hardlinked Q8_0 PLE Shard (20.3 GB)
          </text>
          <text x="20" y="148" fontSize="9.8" fontFamily="var(--mono)" fill="var(--ink-muted)">
            Shared shard 2 across OBLITERATED quants
          </text>
          <text x="20" y="162" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            STRATA_PLE_COMPACT=1 · NTFS hardlink
          </text>

          <rect x="12" y="180" width="260" height="56" rx="5" fill="var(--surface-subtle)" stroke="var(--rule-strong)" strokeWidth="1" />
          <text x="20" y="198" fontSize="11.5" fontWeight="600" fill="var(--ink)">
            Gateway Hot Standby (:11435)
          </text>
          <text x="20" y="214" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            248K tokenizer hot in RAM · warm_start .bin
          </text>
          <text x="20" y="228" fontSize="9.4" fontFamily="var(--mono)" fill="var(--ink-muted)">
            --lazy unloads engine to 0 MiB VRAM
          </text>
        </g>

        {/* Column 3: Remote Compute Pipeline */}
        <g transform="translate(744, 12)">
          <rect
            x="0"
            y="0"
            width="168"
            height="248"
            rx="8"
            fill="var(--surface-elevated)"
            stroke="var(--rule-strong)"
            strokeWidth="1"
            strokeDasharray="4 3"
          />
          <text x="12" y="21" fontSize="12" fontWeight="700" fill="var(--ink)">
            Off-PC Pipeline
          </text>
          <text x="12" y="37" fontSize="10.5" fill="var(--ink-muted)">
            Zero GPU contention
          </text>

          <rect x="10" y="48" width="148" height="86" rx="5" fill="var(--surface-subtle)" stroke="var(--rule)" strokeWidth="1" />
          <text x="18" y="66" fontSize="11" fontWeight="600" fill="var(--ink)">
            VPS (ssh gpu-host)
          </text>
          <text x="18" y="82" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            llama-quantize (CPU)
          </text>
          <text x="18" y="96" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            32-chunk KLD vs Q8_0
          </text>
          <text x="18" y="110" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            strip PLE + blk.40 MTP
          </text>
          <text x="18" y="124" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            /srv/qwen4
          </text>

          <rect x="10" y="144" width="148" height="92" rx="5" fill="var(--surface-subtle)" stroke="var(--rule)" strokeWidth="1" />
          <text x="18" y="162" fontSize="11" fontWeight="600" fill="var(--ink)">
            Colab H100 / A100
          </text>
          <text x="18" y="178" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            GPTQ (damp 1.0)
          </text>
          <text x="18" y="192" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            DFlash2 recalibration
          </text>
          <text x="18" y="206" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            Looped-Qwen4 T=2 eval
          </text>
          <text x="18" y="220" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
            GPU KLD (~15 s)
          </text>
        </g>

        {/* Bottom row: 40-Layer Hybrid Forward Pass */}
        <g transform="translate(8, 280)">
          <text x="0" y="14" fontSize="12" fontWeight="700" fill="var(--ink)">
            Qwen4-35B-A3B Forward Pass ({facts.model.layers} layers · {facts.model.paramsTotalB}B total / {facts.model.paramsActiveB}B active · {facts.model.experts} experts, {facts.model.expertsActive})
          </text>

          {[
            { x: 0, w: 136, title: "Tokens + PLE", sub: "248K vocab + Q8 PLE" },
            { x: 152, w: 214, title: "10 × (3 GDN + 1 QSA)", sub: "DeltaNet + 2048-tok sparse" },
            { x: 382, w: 186, title: "MoE Router (all 40L)", sub: "8 routed + 1 shared" },
            { x: 584, w: 154, title: "Adaptive Loop T=2", sub: "Cosine gate (cd015)" },
            { x: 754, w: 152, title: "Speculative Draft", sub: "blk.40 MTP / DFlash2" },
          ].map((box, i, arr) => (
            <g key={box.title}>
              <rect
                x={box.x}
                y="26"
                width={box.w}
                height="58"
                rx="6"
                fill={i === 1 || i === 4 ? "var(--accent-soft)" : "var(--surface-elevated)"}
                stroke={i === 1 || i === 4 ? "var(--accent)" : "var(--rule-strong)"}
                strokeWidth="1.25"
              />
              <text x={box.x + 10} y="48" fontSize="11.5" fontWeight="600" fill="var(--ink)">
                {box.title}
              </text>
              <text x={box.x + 10} y="66" fontSize="10" fontFamily="var(--mono)" fill="var(--ink-muted)">
                {box.sub}
              </text>
              {i < arr.length - 1 && (
                <line
                  x1={box.x + box.w + 2}
                  y1="55"
                  x2={(arr[i + 1]?.x ?? box.x + box.w + 20) - 4}
                  y2="55"
                  stroke="var(--ink-muted)"
                  strokeWidth="1.5"
                  markerEnd="url(#arrow)"
                />
              )}
            </g>
          ))}
        </g>
      </svg>
    </div>
  );
}
