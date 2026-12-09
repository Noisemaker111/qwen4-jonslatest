// Unit tests for tools/humaneval_sandbox.ts (hardened container flags and fail-closed isolation invariants).
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import path from "node:path";
import { buildContainerCmd, DEFAULT_IMAGE } from "./humaneval_sandbox.ts";

describe("humaneval_sandbox", () => {
  test("buildContainerCmd enforces disposable, read-only, unprivileged, network-disabled limits", () => {
    const cmd = buildContainerCmd("q4-he-test", "/tmp/he_task", DEFAULT_IMAGE);
    expect(cmd[0]).toBe("docker");
    expect(cmd).toContain("--rm");
    expect(cmd).toContain("--network");
    expect(cmd[cmd.indexOf("--network") + 1]).toBe("none");
    expect(cmd).toContain("--read-only");
    expect(cmd).toContain("--cap-drop");
    expect(cmd[cmd.indexOf("--cap-drop") + 1]).toBe("ALL");
    expect(cmd).toContain("--security-opt");
    expect(cmd[cmd.indexOf("--security-opt") + 1]).toBe("no-new-privileges");
    expect(cmd).toContain("--user");
    expect(cmd[cmd.indexOf("--user") + 1]).toBe("65534:65534");
    expect(cmd).toContain("--memory");
    expect(cmd).toContain("--cpus");
    expect(cmd).toContain("--pids-limit");
    expect(cmd).toContain("/work/solution.py");
    expect(cmd.some((a) => a.endsWith(":/work:ro"))).toBe(true);
  });

  test("scorer never writes to /srv/qwen4 and always cleans up containers + workdir on signals", () => {
    const src = readFileSync(path.join(import.meta.dir, "humaneval_sandbox.ts"), "utf8");
    expect(src).not.toContain("/srv/qwen4");
    expect(src).toContain("finally {");
    expect(src).toContain("SIGINT");
    expect(src).toContain("SIGTERM");
    expect(src).toContain("forceRemoveContainer");
  });
});
