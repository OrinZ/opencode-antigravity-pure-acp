import { describe, it } from "node:test"
import assert from "node:assert/strict"
import {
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
