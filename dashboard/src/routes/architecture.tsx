import { createFileRoute } from "@tanstack/react-router";
import { ArchitectureDiagram } from "@/components/ArchitectureDiagram";
import { RooflinesDiagram } from "@/components/RooflinesDiagram";
import { StepAnatomyDiagram } from "@/components/StepAnatomyDiagram";
import { CREDIT_CATEGORIES, RESEARCH_CREDITS } from "@/data/credits";
import { formatInt } from "@/lib/format";
import { QUALITY_BAR_LABEL, QUALITY_KLD_BAR } from "@/lib/goal";
import { deriveMeasuredLatestSummary } from "@/lib/quality";
import { useTelemetryStatus } from "@/lib/query";

function ArchitecturePage() {
  const { data, isLoading } = useTelemetryStatus();

  if (isLoading && !data) {
    return <div className="panel p-8 text-center text-xs mono text-[var(--ink-muted)]">Loading architecture telemetry…</div>;
  }
  if (!data) {
    return <div className="panel p-6 text-sm text-[var(--danger)]">No telemetry available.</div>;
  }

  const { project, pc } = data;
  const { facts, checkpoints } = project;
  const summary = deriveMeasuredLatestSummary(data);

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-lg font-semibold tracking-tight text-[var(--ink)]">System Architecture &amp; Hardware Rooflines</h1>
        <p className="text-xs mono text-[var(--ink-muted)] mt-0.5">
          {facts.model.name} ({facts.model.layout}) · PolyStrata BasinKV across 8 GB VRAM + 64 GiB DDR4
        </p>
      </div>

      <ArchitectureDiagram facts={facts} pc={pc} />

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <RooflinesDiagram facts={facts} summary={summary} />
        <div className="panel overflow-hidden flex flex-col">
          <div className="px-4 py-3 border-b border-[var(--rule)] bg-[var(--surface-elevated)]">
            <h2 className="text-sm font-semibold text-[var(--ink)]">Hardware Memory Bandwidth Budget</h2>
            <p className="text-[11px] mono text-[var(--ink-muted)] mt-0.5">
              Physical limits driving PolyStrata kernel &amp; cache design
            </p>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 divide-y divide-x divide-[var(--rule)] flex-1">
            {[
              { label: "GPU VRAM BW", value: `${facts.hardware.vramBwGbs} GB/s`, sub: facts.hardware.gpu },
              { label: "PCIe 4.0 H2D", value: `${facts.hardware.pcieGbsMeasured} GB/s`, sub: "2×16 MiB pinned DMA" },
              { label: "DDR4 RAM BW", value: `${facts.hardware.ramBwGbs} GB/s`, sub: facts.hardware.ram },
              { label: "Active Params", value: `${facts.model.paramsActiveB}B / ${facts.model.paramsTotalB}B`, sub: facts.model.expertsActive },
              { label: "Hot Expert Cache", value: `~${facts.latest.vramExpertCacheGib.toFixed(1)} GiB`, sub: "VRAM pinned experts" },
              { label: "BasinKV Slot", value: `${formatInt(facts.latest.contextSlot)}`, sub: "4,096 resident · quest · int8" },
            ].map((item) => (
              <div key={item.label} className="p-3.5 flex flex-col justify-center">
                <div className="text-[11px] text-[var(--ink-muted)]">{item.label}</div>
                <div className="text-sm font-semibold mono text-[var(--ink)] mt-0.5">{item.value}</div>
                <div className="text-[10.5px] mono text-[var(--ink-dim)] mt-0.5 truncate">{item.sub}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <section className="space-y-2.5">
        <h2 className="text-sm font-semibold tracking-tight text-[var(--ink)]">
          Decode Step Anatomy (Measured Ref vs Projected Byte Floor)
        </h2>
        <StepAnatomyDiagram facts={facts} />
      </section>

      <section className="panel overflow-hidden">
        <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-elevated)] flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xs font-semibold text-[var(--ink)]">
            Quantization Reference Frontier
          </h2>
          <span className="text-[11px] mono text-[var(--ok)] font-medium">Goal: {QUALITY_BAR_LABEL} vs BF16 (no worse than Q8_0)</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--rule)] text-[var(--ink-dim)] mono text-[11px] bg-[var(--surface-elevated)]/60">
                <th className="py-2 px-4 font-medium">Quantization</th>
                <th className="py-2 px-3 font-medium text-right">BPW</th>
                <th className="py-2 px-3 font-medium text-right">Size (GB)</th>
                <th className="py-2 px-3 font-medium text-right">KLD</th>
                <th className="py-2 px-3 font-medium text-right">Same top-1/p</th>
                <th className="py-2 px-3 font-medium text-right">Expert (MiB)</th>
                <th className="py-2 px-4 font-medium text-right">Roofline tok/s</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--rule)] mono">
              {facts.quantReference.map((q) => {
                const isTargetBand = q.kld > 0 && q.kld <= QUALITY_KLD_BAR;
                return (
                  <tr key={q.quant} className={isTargetBand ? "bg-[var(--accent-soft)]" : "hover:bg-[var(--surface-elevated)]/60"}>
                    <td className="py-2 px-4 font-medium text-[var(--ink)]">{q.quant}</td>
                    <td className="py-2 px-3 text-right">{q.bpw.toFixed(1)}</td>
                    <td className="py-2 px-3 text-right">{q.sizeGb.toFixed(1)}</td>
                    <td className="py-2 px-3 text-right">{q.kld.toFixed(4)}</td>
                    <td className="py-2 px-3 text-right font-semibold text-[var(--ink)]">{q.top1.toFixed(2)}%</td>
                    <td className="py-2 px-3 text-right text-[var(--ink-muted)]">{q.expertMib.toFixed(2)}</td>
                    <td className="py-2 px-4 text-right text-[var(--accent-bright)]">{q.roofTps}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel overflow-hidden">
        <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-elevated)] flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xs font-semibold text-[var(--ink)]">
            Registered Checkpoints ({checkpoints.length})
          </h2>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--rule)] text-[var(--ink-dim)] mono text-[11px] bg-[var(--surface-elevated)]/60">
                <th className="py-2 px-4 font-medium">Checkpoint ID</th>
                <th className="py-2 px-3 font-medium">Status</th>
                <th className="py-2 px-3 font-medium">Backend</th>
                <th className="py-2 px-3 font-medium">Quant</th>
                <th className="py-2 px-3 font-medium text-right">Context</th>
                <th className="py-2 px-4 font-medium">Summary</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--rule)] mono">
              {checkpoints.map((cp) => (
                <tr key={cp.id} className={cp.latest ? "bg-[var(--accent-soft)]" : "hover:bg-[var(--surface-elevated)]/60"}>
                  <td className="py-2 px-4 font-medium text-[var(--ink)] whitespace-nowrap">{cp.id}</td>
                  <td className="py-2 px-3 whitespace-nowrap">
                    {cp.latest ? (
                      <span className="text-[var(--accent-bright)] font-semibold">Latest</span>
                    ) : cp.installed ? (
                      <span className="text-[var(--ok)] font-medium">Installed</span>
                    ) : (
                      <span className="text-[var(--ink-dim)]">Archived</span>
                    )}
                  </td>
                  <td className="py-2 px-3">{cp.backend}</td>
                  <td className="py-2 px-3">{cp.quant}</td>
                  <td className="py-2 px-3 text-right">{cp.context ? formatInt(cp.context) : "256K+"}</td>
                  <td className="py-2 px-4 font-sans text-[var(--ink-muted)]">{cp.name}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section id="credits" className="panel overflow-hidden scroll-mt-16">
        <div className="px-4 py-2.5 border-b border-[var(--rule)] bg-[var(--surface-elevated)] flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xs font-semibold text-[var(--ink)]">
            Credits &amp; Upstream Research ({RESEARCH_CREDITS.length})
          </h2>
          <span className="text-[11px] mono text-[var(--ink-muted)]">
            Synced with CREDITS.md · engines, models, recipes &amp; papers
          </span>
        </div>

        <div className="divide-y divide-[var(--rule)]">
          {CREDIT_CATEGORIES.map((category) => {
            const entries = RESEARCH_CREDITS.filter((c) => c.category === category);
            return (
              <div key={category}>
                <div className="px-4 py-1.5 bg-[var(--surface-subtle)] border-b border-[var(--rule)] text-[11px] font-semibold mono text-[var(--ink-secondary)]">
                  {category}
                </div>
                {/* Desktop compact table */}
                <div className="hidden md:block overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-[var(--rule)] text-[10.5px] text-[var(--ink-dim)] mono">
                        <th className="py-1.5 px-4 font-medium w-[20%]">Project / Paper</th>
                        <th className="py-1.5 px-3 font-medium w-[18%]">Authors</th>
                        <th className="py-1.5 px-3 font-medium w-[24%]">Links</th>
                        <th className="py-1.5 px-4 font-medium">Used / Adapted For</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--rule)]">
                      {entries.map((entry) => (
                        <tr key={entry.id} className="hover:bg-[var(--surface-elevated)]/60 align-top">
                          <td className="py-2 px-4 font-medium text-[var(--ink)] whitespace-nowrap">
                            {entry.name}
                          </td>
                          <td className="py-2 px-3 mono text-[11px] text-[var(--ink-secondary)]">
                            {entry.authors}
                          </td>
                          <td className="py-2 px-3 mono text-[11px]">
                            <div className="flex flex-wrap gap-x-2.5 gap-y-1">
                              {entry.links.map((link) => (
                                <a
                                  key={link.href}
                                  href={link.href}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="text-[var(--accent-bright)] hover:underline whitespace-nowrap"
                                >
                                  {link.label}
                                </a>
                              ))}
                            </div>
                          </td>
                          <td className="py-2 px-4 text-[11.5px] text-[var(--ink-muted)] leading-snug">
                            {entry.contribution}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* Mobile compact rows */}
                <div className="md:hidden divide-y divide-[var(--rule)]">
                  {entries.map((entry) => (
                    <div key={entry.id} className="px-3.5 py-2.5 space-y-1">
                      <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5">
                        <span className="text-xs font-semibold text-[var(--ink)]">{entry.name}</span>
                        <span className="mono text-[10.5px] text-[var(--ink-secondary)]">{entry.authors}</span>
                      </div>
                      <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 mono text-[11px]">
                        {entry.links.map((link) => (
                          <a
                            key={link.href}
                            href={link.href}
                            target="_blank"
                            rel="noreferrer"
                            className="text-[var(--accent-bright)] hover:underline break-words"
                          >
                            {link.label}
                          </a>
                        ))}
                      </div>
                      <p className="text-[11.5px] text-[var(--ink-muted)] leading-snug">{entry.contribution}</p>
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}

export const Route = createFileRoute("/architecture")({
  component: ArchitecturePage,
});
