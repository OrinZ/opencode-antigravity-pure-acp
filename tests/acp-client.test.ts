import { describe, it } from "node:test"
import assert from "node:assert/strict"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import {
  AcpProcess,
  DEFAULT_CONTEXT_LIMIT,
  asNumber,
  buildAgySpawnEnv,
  buildModelCatalog,
  fallbackCatalog,
  isAbortError,
  probeCatalogContextLimits,
  resolveAgyBinary,
  type ProbeableAcpProcess,
} from "../src/acp-client.ts"

describe("buildAgySpawnEnv", () => {
  it("strips API key env vars case-insensitively without mutating input", () => {
    const input: NodeJS.ProcessEnv = {
      PATH: "/usr/bin",
      GEMINI_API_KEY: "secret-1",
      google_api_key: "secret-2",
      Google_Application_Credentials: "/tmp/creds.json",
      AGY_BIN: "/custom/agy",
    }

    const sanitized = buildAgySpawnEnv(input)

    assert.equal(sanitized.GEMINI_API_KEY, undefined)
    assert.equal(sanitized.google_api_key, undefined)
    assert.equal(sanitized.Google_Application_Credentials, undefined)
    assert.equal("GEMINI_API_KEY" in sanitized, false)
    assert.equal(sanitized.PATH, "/usr/bin")
    assert.equal(sanitized.AGY_BIN, "/custom/agy")
    // Verify original input object was not mutated.
    assert.equal(input.GEMINI_API_KEY, "secret-1")
  })
})

describe("resolveAgyBinary", () => {
  it("honors trimmed AGY_BIN override", () => {
    const resolved = resolveAgyBinary({
      AGY_BIN: "  /custom/path/to/agy  ",
      PATH: "",
    })
    assert.equal(resolved, "/custom/path/to/agy")
  })

  it("finds agy binary on PATH", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-bin-test-"))
    try {
      const binName = process.platform === "win32" ? "agy.exe" : "agy"
      const binPath = path.join(tmpDir, binName)
      fs.writeFileSync(binPath, "stub")

      const resolved = resolveAgyBinary({
        PATH: tmpDir,
        HOME: path.join(tmpDir, "missing-home"),
        USERPROFILE: path.join(tmpDir, "missing-profile"),
        LOCALAPPDATA: path.join(tmpDir, "missing-local"),
      })
      assert.equal(resolved, binPath)
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it("falls back to platform binary name when PATH and fallback dirs lack it", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-missing-test-"))
    try {
      const resolved = resolveAgyBinary({
        PATH: path.join(tmpDir, "no-such-bin"),
        HOME: path.join(tmpDir, "no-home"),
        USERPROFILE: path.join(tmpDir, "no-home"),
        LOCALAPPDATA: path.join(tmpDir, "no-local"),
      })
      const expected = process.platform === "win32" ? "agy.exe" : "agy"
      assert.equal(resolved, expected)
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })
})

describe("buildModelCatalog", () => {
  it("groups and sorts variants from configOptions and availableModels", () => {
    const catalog = buildModelCatalog({
      configOptions: [
        {
          id: "model",
          options: [
            { value: "gemini-4-neon", name: "Gemini 4 Neon" },
            { value: "claude-sonnet-5-5", name: "Claude Sonnet 5.5" },
          ],
        },
      ],
      models: {
        availableModels: [
          { modelId: "gemini-4-neon-xhigh", name: "Gemini 4 Neon (XHigh)" },
          { modelId: "gemini-4-neon-low", name: "Gemini 4 Neon (Low)" },
          { modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" },
          { modelId: "claude-sonnet-5-5-medium", name: "Claude Sonnet 5.5 (Medium)" },
          { modelId: "claude-sonnet-5-5-low", name: "Claude Sonnet 5.5 (Low)" },
        ],
      },
    })

    assert.equal(catalog.length, 2)
    assert.deepEqual(catalog[0], {
      id: "gemini-4-neon",
      name: "Gemini 4 Neon",
      family: "gemini-4-neon",
      defaultAcpModelId: "gemini-4-neon-high",
      variants: [
        { id: "low", acpModelId: "gemini-4-neon-low" },
        { id: "high", acpModelId: "gemini-4-neon-high" },
        { id: "xhigh", acpModelId: "gemini-4-neon-xhigh" },
      ],
    })
    assert.deepEqual(catalog[1], {
      id: "claude-sonnet-5-5",
      name: "Claude Sonnet 5.5",
      family: "claude-sonnet-5-5",
      defaultAcpModelId: "claude-sonnet-5-5-medium",
      variants: [
        { id: "low", acpModelId: "claude-sonnet-5-5-low" },
        { id: "medium", acpModelId: "claude-sonnet-5-5-medium" },
      ],
    })
  })

  it("derives base IDs from availableModels when configOptions are omitted", () => {
    const catalog = buildModelCatalog({
      models: {
        availableModels: [
          { modelId: "model-alpha-max", name: "Model Alpha" },
          { modelId: "model-alpha-low", name: "Model Alpha" },
          { modelId: "model-beta", name: "Model Beta" },
        ],
      },
    })

    assert.equal(catalog.length, 2)
    assert.equal(catalog[0]?.id, "model-alpha")
    assert.deepEqual(catalog[0]?.variants, [
      { id: "low", acpModelId: "model-alpha-low" },
      { id: "max", acpModelId: "model-alpha-max" },
    ])
    assert.equal(catalog[0]?.defaultAcpModelId, "model-alpha-low")
    assert.deepEqual(catalog[1], {
      id: "model-beta",
      name: "Model Beta",
      family: "model-beta",
      defaultAcpModelId: "model-beta",
      variants: [],
    })
  })

  it("omits variants when configOption has no matching availableModels", () => {
    const catalog = buildModelCatalog({
      configOptions: [{ id: "model", options: [{ value: "orphan-model", name: "Orphan" }] }],
      models: { availableModels: [] },
    })

    assert.deepEqual(catalog, [
      {
        id: "orphan-model",
        name: "Orphan",
        family: "orphan-model",
        defaultAcpModelId: "orphan-model",
        variants: [],
      },
    ])
  })

  it("keeps prefix-overlapping base IDs separate without stealing variants", () => {
    const catalog = buildModelCatalog({
      configOptions: [
        {
          id: "model",
          options: [
            { value: "gemini-pro-orchestrator-neon", name: "Orchestrator (Neon)" },
            { value: "gemini-pro-orchestrator", name: "Orchestrator (Carbon)" },
            { value: "gemini-pro-orchestrator-argon", name: "Orchestrator (Argon)" },
          ],
        },
      ],
      models: {
        availableModels: [
          { modelId: "gemini-pro-orchestrator-neon", name: "Orchestrator (Neon)" },
          { modelId: "gemini-pro-orchestrator", name: "Orchestrator (Carbon)" },
          { modelId: "gemini-pro-orchestrator-argon", name: "Orchestrator (Argon)" },
        ],
      },
    })

    assert.deepEqual(catalog, [
      {
        id: "gemini-pro-orchestrator-neon",
        name: "Orchestrator (Neon)",
        family: "gemini-pro-orchestrator-neon",
        defaultAcpModelId: "gemini-pro-orchestrator-neon",
        variants: [],
      },
      {
        id: "gemini-pro-orchestrator",
        name: "Orchestrator (Carbon)",
        family: "gemini-pro-orchestrator",
        defaultAcpModelId: "gemini-pro-orchestrator",
        variants: [],
      },
      {
        id: "gemini-pro-orchestrator-argon",
        name: "Orchestrator (Argon)",
        family: "gemini-pro-orchestrator-argon",
        defaultAcpModelId: "gemini-pro-orchestrator-argon",
        variants: [],
      },
    ])
  })

  it("drops bare base IDs and explicit default suffixes when thinking variants exist", () => {
    const catalog = buildModelCatalog({
      configOptions: [
        {
          id: "model",
          options: [{ value: "model-gamma", name: "Model Gamma" }],
        },
      ],
      models: {
        availableModels: [
          { modelId: "model-gamma", name: "Model Gamma" },
          { modelId: "model-gamma-default", name: "Model Gamma (Default)" },
          { modelId: "model-gamma-high", name: "Model Gamma (High)" },
          { modelId: "model-gamma-low", name: "Model Gamma (Low)" },
        ],
      },
    })

    assert.deepEqual(catalog, [
      {
        id: "model-gamma",
        name: "Model Gamma",
        family: "model-gamma",
        defaultAcpModelId: "model-gamma-high",
        variants: [
          { id: "low", acpModelId: "model-gamma-low" },
          { id: "high", acpModelId: "model-gamma-high" },
        ],
      },
    ])
  })
})

describe("fallbackCatalog", () => {
  it("returns non-empty catalog with valid defaults and family context limits", () => {
    const catalog = fallbackCatalog()
    assert.ok(catalog.length > 0)
    for (const model of catalog) {
      assert.ok(model.id.length > 0)
      assert.ok(model.variants.some((v) => v.acpModelId === model.defaultAcpModelId))
      const expected = model.id.startsWith("claude-") ? 1_000_000 : DEFAULT_CONTEXT_LIMIT
      assert.equal(model.contextLimit, expected)
    }
  })
})

describe("probeCatalogContextLimits", () => {
  it("captures initial and per-model usage_update.size across same-size and rejecting models", async () => {
    const catalog = [
      {
        id: "gemini-4-neon",
        name: "Gemini 4 Neon",
        family: "gemini-4-neon",
        defaultAcpModelId: "gemini-4-neon-high",
        variants: [{ id: "high", acpModelId: "gemini-4-neon-high" }],
      },
      {
        id: "claude-sonnet-5-5",
        name: "Claude Sonnet 5.5",
        family: "claude-sonnet-5-5",
        defaultAcpModelId: "claude-sonnet-5-5-high",
        variants: [{ id: "high", acpModelId: "claude-sonnet-5-5-high" }],
      },
      {
        id: "broken-model",
        name: "Broken",
        family: "broken-model",
        defaultAcpModelId: "broken-model-high",
        variants: [{ id: "high", acpModelId: "broken-model-high" }],
      },
      {
        id: "claude-opus-5-5",
        name: "Claude Opus 5.5",
        family: "claude-opus-5-5",
        defaultAcpModelId: "claude-opus-5-5-high",
        variants: [{ id: "high", acpModelId: "claude-opus-5-5-high" }],
      },
      {
        id: "gemini-4-carbon",
        name: "Gemini 4 Carbon",
        family: "gemini-4-carbon",
        defaultAcpModelId: "gemini-4-carbon-high",
        variants: [{ id: "high", acpModelId: "gemini-4-carbon-high" }],
      },
    ]

    const setModelCalls: string[] = []
    const proc: ProbeableAcpProcess = {
      onUpdate: undefined,
      async setModel(_sessionId: string, modelId: string) {
        setModelCalls.push(modelId)
        if (modelId === "broken-model-high") {
          throw new Error("unsupported model")
        }
        queueMicrotask(() => {
          proc.onUpdate?.({ update: { sessionUpdate: "available_commands_update", availableCommands: [] } })
          if (modelId === "claude-sonnet-5-5-high") {
            setTimeout(() => {
              proc.onUpdate?.({ update: { sessionUpdate: "usage_update", used: 0, size: 1_000_000 } })
            }, 2)
          } else if (modelId === "gemini-4-carbon-high") {
            setTimeout(() => {
              proc.onUpdate?.({ update: { sessionUpdate: "usage_update", used: 0, size: 1_048_576 } })
            }, 2)
          }
        })
      },
    }

    const result = await probeCatalogContextLimits(proc, "sess_1", "gemini-4-neon-high", catalog, {
      initialSize: 1_048_576,
      settleMs: 10,
      timeoutMs: 80,
    })

    assert.deepEqual(setModelCalls, [
      "claude-sonnet-5-5-high",
      "broken-model-high",
      "claude-opus-5-5-high",
      "gemini-4-carbon-high",
    ])
    assert.equal(result[0]?.contextLimit, 1_048_576)
    assert.equal(result[1]?.contextLimit, 1_000_000)
    assert.equal(result[2]?.contextLimit, undefined)
    assert.equal(result[3]?.contextLimit, 1_000_000)
    assert.equal(result[4]?.contextLimit, 1_048_576)
  })
})

describe("isAbortError and asNumber", () => {
  it("detects AbortError instances and aborted messages", () => {
    const namedErr = Object.assign(new Error("stopped"), { name: "AbortError" })
    assert.equal(isAbortError(namedErr), true)
    assert.equal(isAbortError(new Error("Request aborted by user")), true)
    assert.equal(isAbortError(new Error("network failure")), false)
  })

  it("returns finite numbers only", () => {
    assert.equal(asNumber(0), 0)
    assert.equal(asNumber(42.5), 42.5)
    assert.equal(asNumber(Number.NaN), undefined)
    assert.equal(asNumber(Number.POSITIVE_INFINITY), undefined)
    assert.equal(asNumber("42"), undefined)
  })
})

describe("AcpProcess stdio transport and wire drain", () => {
  const mockServerScript = [
    'let buf = "";',
    'let activePromptId = null;',
    'const mode = process.env.ACP_TEST_MODE || "echo";',
    'process.stdin.setEncoding("utf8");',
    'process.stdin.on("data", (chunk) => {',
    '  buf += chunk;',
    '  let idx;',
    '  while ((idx = buf.indexOf("\\n")) >= 0) {',
    '    const line = buf.slice(0, idx).trim();',
    '    buf = buf.slice(idx + 1);',
    '    if (!line) continue;',
    '    const msg = JSON.parse(line);',
    '    if (msg.method === "initialize") {',
    '      process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, echoParams: msg.params } }) + "\\n");',
    '    } else if (msg.method === "session/prompt") {',
    '      if (mode === "echo") {',
    '        process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn", bytes: line.length } }) + "\\n");',
    '      } else {',
    '        activePromptId = msg.id;',
    '        process.stdout.write(JSON.stringify({ jsonrpc: "2.0", method: "session/update", params: { update: { sessionUpdate: "prompt_seen" } } }) + "\\n");',
    '      }',
    '    } else if (msg.method === "session/cancel") {',
    '      if (mode === "delay_cancel" && activePromptId !== null) {',
    '        const pid = activePromptId;',
    '        activePromptId = null;',
    '        setTimeout(() => {',
    '          process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: pid, result: { stopReason: "cancelled" } }) + "\\n");',
    '        }, 45);',
    '      }',
    '    }',
    '  }',
    '});',
  ].join("\n")

  it("advertises clientCapabilities.elicitation.form during initialize", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "acp-init-"))
    const proc = new AcpProcess({
      cwd: tmpDir,
      binaryPath: process.execPath,
      spawnArgs: ["-e", mockServerScript],
    })
    try {
      const initResult = await proc.initialize()
      assert.deepEqual(initResult.echoParams?.clientCapabilities, {
        fs: { readTextFile: false, writeTextFile: false },
        terminal: false,
        elicitation: { form: {} },
      })
    } finally {
      await proc.dispose()
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it("ignores buffered stdout messages after dispose()", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "acp-dispose-buf-"))
    const twoLineScript = [
      'let buf = "";',
      'process.stdin.setEncoding("utf8");',
      'process.stdin.on("data", (chunk) => {',
      '  buf += chunk;',
      '  let idx;',
      '  while ((idx = buf.indexOf("\\n")) >= 0) {',
      '    const line = buf.slice(0, idx).trim();',
      '    buf = buf.slice(idx + 1);',
      '    if (!line) continue;',
      '    const msg = JSON.parse(line);',
      '    if (msg.method === "session/prompt") {',
      '      const req1 = JSON.stringify({ jsonrpc: "2.0", id: 101, method: "elicitation/create", params: { mode: "form", sessionId: "sess_1", requestedSchema: { type: "object", properties: { q1: { type: "string", title: "Q1" } } } } });',
      '      const req2 = JSON.stringify({ jsonrpc: "2.0", id: 102, method: "elicitation/create", params: { mode: "form", sessionId: "sess_1", requestedSchema: { type: "object", properties: { q2: { type: "string", title: "Q2" } } } } });',
      '      process.stdout.write(req1 + "\\n" + req2 + "\\n");',
      '    }',
      '  }',
      '});',
    ].join("\n")
    const proc = new AcpProcess({
      cwd: tmpDir,
      binaryPath: process.execPath,
      spawnArgs: ["-e", twoLineScript],
    })
    try {
      let serverRequests = 0
      let disposePromise: Promise<void> | undefined
      proc.onServerRequest = () => {
        serverRequests++
        disposePromise ??= proc.dispose()
      }
      const promptPromise = proc.prompt("sess_1", [{ type: "text", text: "go" }])
      await assert.rejects(promptPromise, /disposed/i)
      assert.ok(disposePromise)
      await disposePromise
      assert.equal(serverRequests, 1)
    } finally {
      await proc.dispose()
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it("handles stdin backpressure on payloads larger than 64 KB without failing", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "acp-backpressure-"))
    const proc = new AcpProcess({
      cwd: tmpDir,
      binaryPath: process.execPath,
      spawnArgs: ["-e", mockServerScript],
    })
    try {
      const largeB64 = "QUJD".repeat(25_000) // 100,000 bytes > Node's 16 KB stdin highWaterMark
      const result = await proc.prompt("sess_bp", [
        { type: "text", text: "Inspect image" },
        { type: "image", data: largeB64, mimeType: "image/png" },
      ])
      assert.equal(result.stopReason, "end_turn")
      assert.ok(result.bytes > 100_000)
      assert.equal(await proc.waitForIdle(200), true)
    } finally {
      await proc.dispose()
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it("tracks wire completion on aborted prompts and respects waitForIdle timeout", async () => {
    const prevMode = process.env.ACP_TEST_MODE
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "acp-drain-"))
    try {
      process.env.ACP_TEST_MODE = "delay_cancel"
      const proc = new AcpProcess({
        cwd: tmpDir,
        binaryPath: process.execPath,
        spawnArgs: ["-e", mockServerScript],
      })
      try {
        let promptSeenResolve!: () => void
        const promptSeen = new Promise<void>((resolve) => {
          promptSeenResolve = resolve
        })
        proc.onUpdate = (params) => {
          if (params?.update?.sessionUpdate === "prompt_seen") promptSeenResolve()
        }

        const ac = new AbortController()
        const promptPromise = proc.prompt("sess_drain", [{ type: "text", text: "wait" }], ac.signal)
        await promptSeen
        ac.abort()
        await assert.rejects(promptPromise, /aborted/i)

        const startedAt = Date.now()
        const idle = await proc.waitForIdle(1_000)
        assert.equal(idle, true)
        assert.ok(Date.now() - startedAt >= 20)
        assert.equal(await proc.waitForIdle(50), true)
      } finally {
        await proc.dispose()
      }

      process.env.ACP_TEST_MODE = "ignore_cancel"
      const stuckProc = new AcpProcess({
        cwd: tmpDir,
        binaryPath: process.execPath,
        spawnArgs: ["-e", mockServerScript],
      })
      try {
        let promptSeenResolve!: () => void
        const promptSeen = new Promise<void>((resolve) => {
          promptSeenResolve = resolve
        })
        stuckProc.onUpdate = (params) => {
          if (params?.update?.sessionUpdate === "prompt_seen") promptSeenResolve()
        }

        const ac = new AbortController()
        const promptPromise = stuckProc.prompt("sess_stuck", [{ type: "text", text: "wait" }], ac.signal)
        await promptSeen
        ac.abort()
        await assert.rejects(promptPromise, /aborted/i)
        assert.equal(await stuckProc.waitForIdle(60), false)
      } finally {
        await stuckProc.dispose()
      }
    } finally {
      if (prevMode === undefined) delete process.env.ACP_TEST_MODE
      else process.env.ACP_TEST_MODE = prevMode
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })
})
