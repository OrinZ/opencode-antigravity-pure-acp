import { describe, it } from "node:test"
import assert from "node:assert/strict"
import {
  Bridge,
  buildPromptBlocks,
  buildUsage,
  extractToolContentText,
  fileDataToBase64,
  finishReasonFor,
  readHeader,
  toolResultText,
} from "../src/bridge.ts"

describe("readHeader", () => {
  it("reads case-insensitively from Headers and plain objects", () => {
    const webHeaders = new Headers({ "X-OpenCode-Session-Id": "sess_123" })
    assert.equal(readHeader(webHeaders, "x-opencode-session-id"), "sess_123")

    const objHeaders = { "X-OpenCode-Agent": "build", "x-empty": "" }
    assert.equal(readHeader(objHeaders, "x-opencode-agent"), "build")
    assert.equal(readHeader(objHeaders, "X-OPENCODE-AGENT"), "build")
    assert.equal(readHeader(objHeaders, "x-empty"), undefined)
    assert.equal(readHeader(objHeaders, "x-missing"), undefined)
    assert.equal(readHeader(undefined, "x-missing"), undefined)
  })
})

describe("buildUsage", () => {
  it("maps camelCase and snake_case token fields and clamps negative remainders", () => {
    assert.deepEqual(
      buildUsage({
        inputTokens: 1000,
        outputTokens: 300,
        cachedReadTokens: 700,
        cachedWriteTokens: 500,
        thoughtTokens: 400,
      }),
      {
        inputTokens: {
          total: 1000,
          noCache: 0,
          cacheRead: 700,
          cacheWrite: 300,
        },
        outputTokens: {
          total: 300,
          text: 0,
          reasoning: 400,
        },
      },
    )

    assert.deepEqual(
      buildUsage({
        total_tokens: 550,
        output_tokens: 150,
        cached_read_tokens: 100,
        thought_tokens: 50,
      }),
      {
        inputTokens: {
          total: 400,
          noCache: 300,
          cacheRead: 100,
          cacheWrite: undefined,
        },
        outputTokens: {
          total: 150,
          text: 100,
          reasoning: 50,
        },
      },
    )

    assert.deepEqual(buildUsage(undefined, 2048), {
      inputTokens: {
        total: 2048,
        noCache: 2048,
        cacheRead: undefined,
        cacheWrite: undefined,
      },
      outputTokens: {
        total: undefined,
        text: undefined,
        reasoning: undefined,
      },
    })
  })

  it("prioritizes live contextUsed over cumulative multi-tool tokens and preserves cache ratio", () => {
    assert.deepEqual(
      buildUsage(
        {
          inputTokens: 11001,
          outputTokens: 47,
          cachedReadTokens: 0,
          cachedWriteTokens: 0,
          thoughtTokens: 43,
          totalTokens: 11048,
        },
        11048,
      ),
      {
        inputTokens: { total: 11001, noCache: 11001, cacheRead: 0, cacheWrite: 0 },
        outputTokens: { total: 47, text: 4, reasoning: 43 },
      },
    )

    const geminiMultiTool = buildUsage(
      {
        inputTokens: 5030,
        outputTokens: 96,
        cachedReadTokens: 17955,
        cachedWriteTokens: 0,
        thoughtTokens: 0,
        totalTokens: 23081,
      },
      11927,
    )
    assert.deepEqual(geminiMultiTool, {
      inputTokens: { total: 11831, noCache: 2589, cacheRead: 9242, cacheWrite: 0 },
      outputTokens: { total: 96, text: 96, reasoning: 0 },
    })
    assert.equal(geminiMultiTool.inputTokens.total + geminiMultiTool.outputTokens.total, 11927)
    const geminiExpectedRatio = 17955 / 22985
    const geminiActualRatio = geminiMultiTool.inputTokens.cacheRead / geminiMultiTool.inputTokens.total
    assert.ok(Math.abs(geminiActualRatio - geminiExpectedRatio) < 0.001)

    assert.deepEqual(
      buildUsage(
        {
          inputTokens: 1226,
          outputTokens: 85,
          cachedReadTokens: 31127,
          cachedWriteTokens: 0,
          thoughtTokens: 0,
          totalTokens: 32438,
        },
        16547,
      ),
      {
        inputTokens: { total: 16462, noCache: 624, cacheRead: 15838, cacheWrite: 0 },
        outputTokens: { total: 85, text: 85, reasoning: 0 },
      },
    )

    const compactedTurn = buildUsage(
      {
        inputTokens: 120000,
        cachedReadTokens: 645000,
        outputTokens: 12000,
        thoughtTokens: 5000,
        totalTokens: 777000,
      },
      45000,
    )
    assert.deepEqual(compactedTurn, {
      inputTokens: { total: 33000, noCache: 5176, cacheRead: 27824, cacheWrite: undefined },
      outputTokens: { total: 12000, text: 7000, reasoning: 5000 },
    })
    assert.equal(compactedTurn.inputTokens.total + compactedTurn.outputTokens.total, 45000)
  })

  it("distinguishes exclusive vs inclusive inputTokens and clamps edge cases", () => {
    assert.deepEqual(
      buildUsage({
        inputTokens: 5030,
        outputTokens: 96,
        cachedReadTokens: 17955,
        cachedWriteTokens: 0,
        thoughtTokens: 0,
        totalTokens: 23081,
      }),
      {
        inputTokens: { total: 22985, noCache: 5030, cacheRead: 17955, cacheWrite: 0 },
        outputTokens: { total: 96, text: 96, reasoning: 0 },
      },
    )

    assert.deepEqual(
      buildUsage({
        inputTokens: 1000,
        cachedReadTokens: 700,
        outputTokens: 300,
        totalTokens: 1300,
      }),
      {
        inputTokens: { total: 1000, noCache: 300, cacheRead: 700, cacheWrite: undefined },
        outputTokens: { total: 300, text: 300, reasoning: undefined },
      },
    )

    assert.deepEqual(
      buildUsage(
        {
          inputTokens: 500,
          outputTokens: 100,
          totalTokens: 600,
        },
        0,
      ),
      {
        inputTokens: { total: 500, noCache: 500, cacheRead: undefined, cacheWrite: undefined },
        outputTokens: { total: 100, text: 100, reasoning: undefined },
      },
    )

    assert.deepEqual(
      buildUsage(
        {
          inputTokens: 500,
          outputTokens: 300,
          cachedReadTokens: 100,
          totalTokens: 800,
        },
        150,
      ),
      {
        inputTokens: { total: 0, noCache: 0, cacheRead: 0, cacheWrite: undefined },
        outputTokens: { total: 300, text: 300, reasoning: undefined },
      },
    )
  })
})

describe("Bridge catalog limits and caching", () => {
  it("records runtime model context limits and invalidates incomplete caches", async () => {
    const store = new Map<string, any>()
    let reloadCount = 0
    const bridge = new Bridge(
      {
        storage: {
          get: async (k: string) => store.get(k),
          set: async (k: string, v: any) => {
            store.set(k, v)
          },
          remove: async (k: string) => {
            store.delete(k)
          },
        },
      },
      process.cwd(),
      () => {
        reloadCount++
      },
    )

    assert.equal(bridge.recordModelContextLimit("claude-sonnet-5-5", 1_000_000), false)
    assert.equal(reloadCount, 0)

    assert.equal(bridge.recordModelContextLimit("claude-sonnet-5-5", 200_000), true)
    assert.equal(reloadCount, 1)
    const updated = bridge.catalog.find((m) => m.id === "claude-sonnet-5-5")
    assert.equal(updated?.contextLimit, 200_000)

    assert.equal(bridge.recordModelContextLimit("claude-sonnet-5-5", 200_000), false)
    assert.equal(bridge.recordModelContextLimit("unknown-model", 500_000), false)
    assert.equal(reloadCount, 1)

    await new Promise((r) => setTimeout(r, 0))
    const persisted = store.get("antigravity-acp:model-catalog:v2")
    assert.equal(persisted?.version, 2)
    assert.equal(
      persisted?.models?.find((m: any) => m.id === "claude-sonnet-5-5")?.contextLimit,
      200_000,
    )

    store.set("antigravity-acp:model-catalog:v2", {
      version: 2,
      updatedAt: Date.now(),
      models: [{ id: "m1", name: "M1", family: "m1", defaultAcpModelId: "m1", variants: [{ id: "default", acpModelId: "m1" }] }],
    })
    assert.equal(await bridge.loadCatalog(), true)

    store.set("antigravity-acp:model-catalog:v2", {
      version: 2,
      updatedAt: Date.now(),
      models: [
        {
          id: "m1",
          name: "M1",
          family: "m1",
          defaultAcpModelId: "m1",
          variants: [{ id: "default", acpModelId: "m1" }],
          contextLimit: 1_000_000,
        },
      ],
    })
    assert.equal(await bridge.loadCatalog(), false)
  })
})

describe("finishReasonFor", () => {
  it("normalizes ACP stop reasons", () => {
    assert.deepEqual(finishReasonFor("max_tokens"), { unified: "length", raw: "max_tokens" })
    assert.deepEqual(finishReasonFor("refusal"), { unified: "content-filter", raw: "refusal" })
    assert.deepEqual(finishReasonFor("cancelled"), { unified: "stop", raw: "cancelled" })
    assert.deepEqual(finishReasonFor("error"), { unified: "error", raw: "error" })
    assert.deepEqual(finishReasonFor(undefined), { unified: "stop", raw: "end_turn" })
  })
})

describe("fileDataToBase64", () => {
  it("accepts Uint8Array, data URLs, and valid raw base64, and rejects paths/URLs", () => {
    assert.equal(fileDataToBase64(new Uint8Array([1, 2, 3])), "AQID")

    const sampleB64 = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU="
    assert.equal(fileDataToBase64(`data:image/png;base64,${sampleB64}`), sampleB64)
    assert.equal(fileDataToBase64(sampleB64), sampleB64)

    assert.equal(fileDataToBase64("https://example.com/image.png"), undefined)
    assert.equal(fileDataToBase64("C:\\Users\\test\\file.png"), undefined)
    assert.equal(fileDataToBase64("blob:abc"), undefined)
    assert.equal(fileDataToBase64("short=="), undefined)
  })
})

describe("buildPromptBlocks", () => {
  it("extracts only the latest non-system user message and formats parts", () => {
    const sampleB64 = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU="
    const blocks = buildPromptBlocks([
      { role: "system", content: [{ type: "text", text: "System prompt" }] },
      { role: "user", content: [{ type: "text", text: "Earlier user message" }] },
      { role: "assistant", content: [{ type: "text", text: "Assistant reply" }] },
      {
        role: "user",
        content: [
          { type: "text", text: "Latest prompt" },
          { type: "file", mediaType: "image/png", data: `data:image/png;base64,${sampleB64}` },
          { type: "file", mediaType: "application/pdf", filename: "spec.pdf", data: sampleB64 },
        ],
      },
    ])

    assert.deepEqual(blocks, [
      { type: "text", text: "Latest prompt" },
      { type: "image", data: sampleB64, mimeType: "image/png" },
      { type: "text", text: "[Attached file: spec.pdf]" },
    ])
  })

  it("falls back to Continue. when no usable user content exists", () => {
    assert.deepEqual(buildPromptBlocks([]), [{ type: "text", text: "Continue." }])
    assert.deepEqual(
      buildPromptBlocks([{ role: "system", content: [{ type: "text", text: "ignored" }] }]),
      [{ type: "text", text: "Continue." }],
    )
  })
})

describe("extractToolContentText and toolResultText", () => {
  it("formats ACP tool content blocks", () => {
    const update = {
      content: [
        { type: "text", text: "line 1" },
        { type: "content", content: { type: "resource", resource: { text: "file body" } } },
        { type: "content", content: { type: "resource_link", name: "README.md" } },
        { type: "diff", path: "src/index.ts" },
        { type: "terminal", terminalId: "term_1" },
      ],
    }

    assert.equal(
      extractToolContentText(update),
      ["line 1", "file body", "[resource: README.md]", "Updated src/index.ts", "[terminal: term_1]"].join("\n"),
    )
    assert.equal(toolResultText(update, "fallback"), extractToolContentText(update))
  })

  it("falls back to fallbackText, rawOutput, and status", () => {
    assert.equal(toolResultText({}, "cached output"), "cached output")
    assert.equal(toolResultText({ rawOutput: "raw text" }), "raw text")
    assert.equal(
      toolResultText({ status: "failed", rawOutput: { error: "permission denied" } }),
      "permission denied",
    )
    assert.deepEqual(toolResultText({ status: "completed", rawOutput: { ok: true, count: 2 } }), {
      ok: true,
      count: 2,
    })
    assert.deepEqual(toolResultText({ status: "cancelled" }), { status: "cancelled" })
  })
})
