import { describe, it } from "node:test"
import assert from "node:assert/strict"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { pathToFileURL } from "node:url"
import {
  Bridge,
  DISMISSED_QUESTION_MESSAGE,
  FORM_EVENT_TYPES,
  SESSION_EVENT_TYPES,
  buildPromptBlocks,
  buildUsage,
  extractToolContentText,
  extractUrlString,
  fileDataToBase64,
  finishReasonFor,
  isTextMimeType,
  readHeader,
  resolveLocalFilePath,
  resolveModelTarget,
  sanitizeContextMessages,
  subscribeBridgeEvents,
  toolResultText,
  type BridgeAcpProcess,
  type BridgeOptions,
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
    assert.deepEqual(bridge.catalog[0]?.variants, [])
    await new Promise((r) => setTimeout(r, 0))
    assert.deepEqual(store.get("antigravity-acp:model-catalog:v2")?.models?.[0]?.variants, [])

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
    assert.deepEqual(bridge.catalog[0]?.variants, [])
    await new Promise((r) => setTimeout(r, 0))
    assert.deepEqual(store.get("antigravity-acp:model-catalog:v2")?.models?.[0]?.variants, [])
    assert.equal(store.get("antigravity-acp:model-catalog:v2")?.models?.[0]?.contextLimit, 1_000_000)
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
    assert.equal(fileDataToBase64(`data:text/plain;charset=utf-8;base64,${sampleB64}`), sampleB64)
    assert.equal(fileDataToBase64(new URL(`data:image/png;base64,${sampleB64}`)), sampleB64)
    assert.equal(fileDataToBase64(sampleB64), sampleB64)

    assert.equal(fileDataToBase64("https://example.com/image.png"), undefined)
    assert.equal(fileDataToBase64(new URL("https://example.com/image.png")), undefined)
    assert.equal(fileDataToBase64("C:\\Users\\test\\file.png"), undefined)
    assert.equal(fileDataToBase64("blob:abc"), undefined)
    assert.equal(fileDataToBase64("short=="), undefined)
  })
})

describe("attachment URL and MIME helpers", () => {
  it("recognizes text/code MIME types and extracts file/http URLs", () => {
    assert.equal(isTextMimeType("text/plain; charset=utf-8"), true)
    assert.equal(isTextMimeType("application/json"), true)
    assert.equal(isTextMimeType("application/ld+json"), true)
    assert.equal(isTextMimeType("application/pdf"), false)
    assert.equal(isTextMimeType("image/png"), false)

    assert.equal(extractUrlString(new URL("https://example.com/a.pdf")), "https://example.com/a.pdf")
    assert.equal(extractUrlString("  file:///C:/tmp/a.pdf "), "file:///C:/tmp/a.pdf")
    assert.equal(extractUrlString(new URL("data:text/plain;base64,SGVsbG8=")), undefined)
    assert.equal(extractUrlString("C:\\tmp\\a.pdf"), undefined)

    const resolved = resolveLocalFilePath(pathToFileURL(path.resolve("package.json")).href)
    assert.equal(resolved, path.resolve("package.json"))
    assert.equal(resolveLocalFilePath("https://example.com/a.pdf"), undefined)
  })
})

describe("buildPromptBlocks", () => {
  it("extracts the latest non-system user turn and formats parts", () => {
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

  it("embeds inline text/code files as ACP resource blocks", () => {
    const textBody = '{"ok":true,"count":42}'
    const textB64 = Buffer.from(textBody, "utf8").toString("base64")
    const mdBody = "# Notes\nHello world"
    const mdB64 = Buffer.from(mdBody, "utf8").toString("base64")

    const blocks = buildPromptBlocks([
      {
        role: "user",
        content: [
          {
            type: "file",
            mediaType: "application/json",
            filename: "config.json",
            data: `data:application/json;charset=utf-8;base64,${textB64}`,
          },
          {
            type: "file",
            mediaType: "text/markdown",
            filename: "README.md",
            data: mdB64,
          },
        ],
      },
    ])

    assert.deepEqual(blocks, [
      {
        type: "resource",
        resource: {
          uri: "attachment:///config.json",
          mimeType: "application/json",
          text: textBody,
        },
      },
      {
        type: "resource",
        resource: {
          uri: "attachment:///README.md",
          mimeType: "text/markdown",
          text: mdBody,
        },
      },
    ])
  })

  it("stages inline PDFs and converts paired local OpenCode files without redundant staging", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "bridge-blocks-"))
    try {
      const localPdf = path.join(tmpDir, "local-doc.pdf")
      const localTxt = path.join(tmpDir, "notes.txt")
      const localPng = path.join(tmpDir, "pic.png")
      fs.writeFileSync(localPdf, "%PDF-1.4\n")
      fs.writeFileSync(localTxt, "hello local text")
      const pngBytes = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])
      fs.writeFileSync(localPng, pngBytes)

      const stagedPayloads: Array<{ bytes: Uint8Array; filename?: string; mediaType: string }> = []
      const stageOut = path.join(tmpDir, "staged-inline.pdf")
      const blocks = buildPromptBlocks(
        [
          {
            role: "user",
            content: [
              { type: "text", text: `Attached file: ${localPdf}` },
              {
                type: "file",
                mediaType: "application/pdf",
                filename: "local-doc.pdf",
                data: Buffer.from("%PDF-1.4\n").toString("base64"),
              },
              { type: "text", text: `Attached file: ${localTxt}` },
              {
                type: "file",
                mediaType: "text/plain",
                filename: "notes.txt",
                data: Buffer.from("hello local text").toString("base64"),
              },
              {
                type: "file",
                mediaType: "application/pdf",
                filename: "pasted.pdf",
                data: new Uint8Array([37, 80, 68, 70]),
              },
              {
                type: "file",
                mediaType: "application/pdf",
                filename: "remote.pdf",
                data: new URL("https://example.com/remote.pdf"),
              },
              {
                type: "file",
                mediaType: "image/png",
                filename: "pic.png",
                data: new URL(pathToFileURL(localPng).href),
              },
            ],
          },
        ],
        {
          stageFile: (bytes, filename, mediaType) => {
            stagedPayloads.push({ bytes, filename, mediaType })
            return stageOut
          },
        },
      )

      assert.equal(stagedPayloads.length, 1)
      assert.equal(stagedPayloads[0]?.filename, "pasted.pdf")
      assert.deepEqual(blocks, [
        {
          type: "resource_link",
          uri: pathToFileURL(localPdf).href,
          name: "local-doc.pdf",
          mimeType: "application/pdf",
        },
        {
          type: "resource",
          resource: {
            uri: pathToFileURL(localTxt).href,
            mimeType: "text/plain",
            text: "hello local text",
          },
        },
        {
          type: "resource_link",
          uri: pathToFileURL(stageOut).href,
          name: "pasted.pdf",
          mimeType: "application/pdf",
        },
        {
          type: "resource_link",
          uri: "https://example.com/remote.pdf",
          name: "remote.pdf",
          mimeType: "application/pdf",
        },
        {
          type: "image",
          data: pngBytes.toString("base64"),
          mimeType: "image/png",
        },
      ])
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it("handles mediaRefs for local files, URLs, and opaque provider refs", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "bridge-mediarefs-"))
    try {
      const localImg = path.join(tmpDir, "shot.png")
      const localPdf = path.join(tmpDir, "spec.pdf")
      const imgBytes = Buffer.from([137, 80, 78, 71])
      fs.writeFileSync(localImg, imgBytes)
      fs.writeFileSync(localPdf, "%PDF-1.4\n")

      const blocks = buildPromptBlocks(
        [{ role: "user", content: [{ type: "text", text: "Check these" }] }],
        {
          mediaRefs: [
            { id: pathToFileURL(localImg).href, mediaType: "image/png", filename: "shot.png" },
            { id: localPdf, mediaType: "application/pdf", filename: "spec.pdf" },
            { id: "https://example.com/doc.pdf", mediaType: "application/pdf", filename: "doc.pdf" },
            { id: "file_123", provider: "openai", mediaType: "application/pdf", filename: "opaque.pdf" },
          ],
        },
      )

      assert.deepEqual(blocks, [
        { type: "text", text: "Check these" },
        { type: "image", data: imgBytes.toString("base64"), mimeType: "image/png" },
        { type: "resource_link", uri: pathToFileURL(localPdf).href, name: "spec.pdf", mimeType: "application/pdf" },
        { type: "resource_link", uri: "https://example.com/doc.pdf", name: "doc.pdf", mimeType: "application/pdf" },
        {
          type: "text",
          text: "[Attached media reference: opaque.pdf (application/pdf, provider: openai, ref: file_123)]",
        },
      ])
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it("collects consecutive trailing user messages across system notices, supports string content, and isolates file pairing", () => {
    const sampleB64 = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU="
    const blocks = buildPromptBlocks([
      { role: "system", content: [{ type: "text", text: "System prompt" }] },
      { role: "user", content: [{ type: "text", text: "Earlier pre-assistant user message" }] },
      { role: "assistant", content: [{ type: "text", text: "Assistant reply" }] },
      { role: "user", content: [{ type: "text", text: "Inline comment 1" }] },
      { role: "user", content: "Inline comment 2 (string)" },
      { role: "system", content: [{ type: "text", text: "Date updated" }] },
      {
        role: "user",
        content: [
          { type: "text", text: "Inline comment 3" },
          { type: "image", data: sampleB64 }, // non-file part ignored safely
        ],
      },
      {
        role: "user",
        content: [
          { type: "text", text: "Main prompt" },
          { type: "file", mediaType: "image/png", data: `data:image/png;base64,${sampleB64}` },
        ],
      },
    ])

    assert.deepEqual(blocks, [
      {
        type: "text",
        text: "Inline comment 1\n\nInline comment 2 (string)\n\nInline comment 3\n\nMain prompt",
      },
      { type: "image", data: sampleB64, mimeType: "image/png" },
    ])

    // Preceding message ending with "Attached file: <path>" must not be paired with a file part in the next user message.
    const existingLocalFile = path.resolve("package.json")
    const stagedPayloads: Array<{ filename?: string; mediaType: string }> = []
    const stageOut = path.join(os.tmpdir(), "isolated-pasted.pdf")
    const isolated = buildPromptBlocks(
      [
        { role: "user", content: [{ type: "text", text: `Attached file: ${existingLocalFile}` }] },
        {
          role: "user",
          content: [
            {
              type: "file",
              mediaType: "application/pdf",
              filename: "pasted.pdf",
              data: new Uint8Array([37, 80, 68, 70]),
            },
          ],
        },
      ],
      {
        fileExists: (p) => p === existingLocalFile,
        stageFile: (_bytes, filename, mediaType) => {
          stagedPayloads.push({ filename, mediaType })
          return stageOut
        },
      },
    )

    assert.equal(stagedPayloads.length, 1)
    assert.deepEqual(isolated, [
      { type: "text", text: `Attached file: ${existingLocalFile}` },
      {
        type: "resource_link",
        uri: pathToFileURL(stageOut).href,
        name: "pasted.pdf",
        mimeType: "application/pdf",
      },
    ])
  })

  it("prepends prior conversation history when includeHistory is true and skips it on brand-new chats", () => {
    const sampleB64 = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU="
    const withHistory = buildPromptBlocks(
      [
        { role: "system", content: [{ type: "text", text: "Outer system prompt" }] },
        { role: "user", content: [{ type: "text", text: "Earlier task" }] },
        { role: "assistant", content: [{ type: "text", text: "Done editing src/app.ts." }] },
        { role: "user", content: [{ type: "text", text: "Quick /btw question?" }] },
      ],
      { includeHistory: true },
    )
    assert.equal(withHistory.length, 1)
    assert.equal(withHistory[0]?.type, "text")
    const text0 = (withHistory[0] as any).text as string
    assert.ok(text0.startsWith("<prior_conversation>\n"))
    assert.ok(text0.includes("[User]\nEarlier task"))
    assert.ok(text0.includes("[Assistant]\nDone editing src/app.ts."))
    assert.ok(text0.endsWith("</prior_conversation>\n\nQuick /btw question?"))
    assert.equal(text0.includes("Outer system prompt"), false)

    // Image-only current turn inserts a leading text block before the image block.
    const imageTurnWithHistory = buildPromptBlocks(
      [
        { role: "user", content: [{ type: "text", text: "Check screenshot next" }] },
        { role: "assistant", content: [{ type: "text", text: "Ready." }] },
        { role: "user", content: [{ type: "file", mediaType: "image/png", data: `data:image/png;base64,${sampleB64}` }] },
      ],
      { includeHistory: true },
    )
    assert.equal(imageTurnWithHistory.length, 2)
    assert.equal(imageTurnWithHistory[0]?.type, "text")
    assert.ok(((imageTurnWithHistory[0] as any).text as string).includes("[Assistant]\nReady."))
    assert.deepEqual(imageTurnWithHistory[1], { type: "image", data: sampleB64, mimeType: "image/png" })

    // Brand-new chat (no prior messages) with includeHistory: true leaves prompt untouched.
    assert.deepEqual(
      buildPromptBlocks(
        [
          { role: "system", content: [{ type: "text", text: "Outer system prompt" }] },
          { role: "user", content: [{ type: "text", text: "Hello" }] },
        ],
        { includeHistory: true },
      ),
      [{ type: "text", text: "Hello" }],
    )

    // Intervening turns wrap in <intervening_conversation>, while includeHistory takes precedence if both are set.
    const withIntervening = buildPromptBlocks(
      [
        { role: "user", content: [{ type: "text", text: "U1" }] },
        { role: "assistant", content: [{ type: "text", text: "A1" }] },
        { role: "user", content: [{ type: "text", text: "Back to Antigravity" }] },
      ],
      {
        interveningMessages: [
          { role: "user", content: [{ type: "text", text: "Claude Q" }] },
          { role: "assistant", content: [{ type: "text", text: "Claude A" }] },
        ],
      },
    )
    assert.equal(withIntervening.length, 1)
    const intText = (withIntervening[0] as any).text as string
    assert.ok(intText.startsWith("<intervening_conversation>\n"))
    assert.ok(intText.includes("[User]\nClaude Q"))
    assert.ok(intText.includes("[Assistant]\nClaude A"))
    assert.ok(intText.endsWith("</intervening_conversation>\n\nBack to Antigravity"))

    const bothSet = buildPromptBlocks(
      [
        { role: "user", content: [{ type: "text", text: "U1" }] },
        { role: "assistant", content: [{ type: "text", text: "A1" }] },
        { role: "user", content: [{ type: "text", text: "Back to Antigravity" }] },
      ],
      {
        includeHistory: true,
        interveningMessages: [{ role: "user", content: [{ type: "text", text: "Should not wrap" }] }],
      },
    )
    assert.equal(bothSet.length, 1)
    const bothText = (bothSet[0] as any).text as string
    assert.ok(bothText.startsWith("<prior_conversation>\n"))
    assert.equal(bothText.includes("<intervening_conversation>"), false)
    assert.ok(bothText.endsWith("</prior_conversation>\n\nBack to Antigravity"))
  })

  it("falls back to Continue. when no usable user content exists", () => {
    assert.deepEqual(buildPromptBlocks([]), [{ type: "text", text: "Continue." }])
    assert.deepEqual(
      buildPromptBlocks([{ role: "system", content: [{ type: "text", text: "ignored" }] }]),
      [{ type: "text", text: "Continue." }],
    )
  })
})

describe("sanitizeContextMessages", () => {
  it("resolves latest-user media refs without plain-object media parts and keeps fallbacks for others", () => {
    const absPath = path.resolve("README.md")
    const result = sanitizeContextMessages([
      {
        role: "user",
        content: [
          {
            type: "media",
            media: { source: { type: "ref", provider: "local", id: "file:///old.pdf" }, mediaType: "application/pdf" },
            filename: "old.pdf",
          },
        ],
      },
      {
        role: "assistant",
        content: [{ type: "compaction", provider: "openai", text: "summary" }],
      },
      {
        role: "assistant",
        content: [{ type: "effort", effort: "high", previous: "low" }],
      },
      {
        role: "user",
        content: [
          { type: "text", text: "Analyze these" },
          {
            type: "media",
            media: { source: { type: "ref", provider: "local", id: absPath }, mediaType: "text/markdown" },
            filename: "README.md",
          },
          {
            type: "media",
            media: { source: { type: "ref", provider: "openai", id: "file_999" }, mediaType: "application/pdf" },
            filename: "cloud.pdf",
          },
        ],
      },
    ])

    assert.deepEqual(result.latestUserMediaRefs, [
      { id: absPath, provider: "local", mediaType: "text/markdown", filename: "README.md" },
    ])
    assert.deepEqual(result.messages, [
      {
        role: "user",
        content: [
          {
            type: "text",
            text: "[Attached media reference: old.pdf (application/pdf, provider: local, ref: file:///old.pdf)]",
          },
        ],
      },
      {
        role: "assistant",
        content: [{ type: "text", text: "[Prior assistant step]" }],
      },
      {
        role: "assistant",
        content: [{ type: "text", text: "[Prior assistant step]" }],
      },
      {
        role: "user",
        content: [
          { type: "text", text: "Analyze these" },
          {
            type: "text",
            text: "[Attached media reference: cloud.pdf (application/pdf, provider: openai, ref: file_999)]",
          },
        ],
      },
    ])
  })

  it("collects resolvable media refs across consecutive trailing user messages and interleaved system notices", () => {
    const readmePath = path.resolve("README.md")
    const pkgPath = path.resolve("package.json")
    const result = sanitizeContextMessages([
      {
        role: "user",
        content: [
          {
            type: "media",
            media: { source: { type: "ref", provider: "local", id: readmePath }, mediaType: "text/markdown" },
            filename: "old-README.md",
          },
        ],
      },
      {
        role: "assistant",
        content: [{ type: "text", text: "Done." }],
      },
      {
        role: "user",
        content: [
          { type: "text", text: "Comment 1" },
          {
            type: "media",
            media: { source: { type: "ref", provider: "local", id: readmePath }, mediaType: "text/markdown" },
            filename: "README.md",
          },
        ],
      },
      {
        role: "system",
        content: [{ type: "text", text: "System notice" }],
      },
      {
        role: "user",
        content: [
          { type: "text", text: "Main prompt" },
          {
            type: "media",
            media: { source: { type: "ref", provider: "local", id: pkgPath }, mediaType: "application/json" },
            filename: "package.json",
          },
          {
            type: "media",
            media: { source: { type: "ref", provider: "openai", id: "file_999" }, mediaType: "application/pdf" },
            filename: "cloud.pdf",
          },
        ],
      },
    ])

    assert.deepEqual(result.latestUserMediaRefs, [
      { id: readmePath, provider: "local", mediaType: "text/markdown", filename: "README.md" },
      { id: pkgPath, provider: "local", mediaType: "application/json", filename: "package.json" },
    ])
    assert.deepEqual(result.messages, [
      {
        role: "user",
        content: [
          {
            type: "text",
            text: `[Attached media reference: old-README.md (text/markdown, provider: local, ref: ${readmePath})]`,
          },
        ],
      },
      {
        role: "assistant",
        content: [{ type: "text", text: "Done." }],
      },
      {
        role: "user",
        content: [{ type: "text", text: "Comment 1" }],
      },
      {
        role: "system",
        content: [{ type: "text", text: "System notice" }],
      },
      {
        role: "user",
        content: [
          { type: "text", text: "Main prompt" },
          {
            type: "text",
            text: "[Attached media reference: cloud.pdf (application/pdf, provider: openai, ref: file_999)]",
          },
        ],
      },
    ])
  })
})

function createTestStorage() {
  const map = new Map<string, any>()
  return {
    get: async (k: string) => map.get(k),
    set: async (k: string, v: any) => {
      map.set(k, v)
    },
    remove: async (k: string) => {
      map.delete(k)
    },
  }
}

async function readAllChunks(stream: ReadableStream<any>): Promise<any[]> {
  const reader = stream.getReader()
  const chunks: any[] = []
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(value)
  }
  return chunks
}

function createMockAcpProcess<T extends Record<string, any> = Record<string, never>>(
  overrides: Partial<BridgeAcpProcess> | ((proc: BridgeAcpProcess) => Partial<BridgeAcpProcess> & T) = {},
): BridgeAcpProcess & T {
  let closed = false
  const proc: BridgeAcpProcess = {
    get isClosed() {
      return closed
    },
    initialize: async () => ({}),
    authenticate: async () => ({}),
    newSession: async () => ({ sessionId: "acp_1" }),
    resumeSession: async (id) => ({ sessionId: id }),
    setModel: async () => ({}),
    setMode: async () => ({}),
    setConfigOption: async () => ({}),
    prompt: async () => ({ stopReason: "end_turn" }),
    closeSession: async () => undefined,
    notify: () => undefined,
    replyResult: () => undefined,
    replyError: () => undefined,
    setActiveSession: () => undefined,
    waitForIdle: async () => true,
    dispose: async () => {
      closed = true
    },
  }
  const extra = typeof overrides === "function" ? overrides(proc) : overrides
  const customDispose = extra.dispose
  Object.assign(proc, extra)
  if (customDispose) {
    proc.dispose = async () => {
      closed = true
      await customDispose()
    }
  }
  return proc as BridgeAcpProcess & T
}

describe("Bridge turn serialization and attachment lifecycle", () => {
  it("cancels and drains in-flight turns before starting the next session/prompt", async () => {
    const storage = createTestStorage()
    const procs: any[] = []
    let inflightPrompts = 0
    let maxConcurrentPrompts = 0

    const bridge = new Bridge(
      {
        storage,
        session: {
          get: async () => ({ location: { directory: process.cwd() } }),
          update: async () => undefined,
        },
      },
      process.cwd(),
      () => undefined,
      {
        cancelDrainTimeoutMs: 500,
        createProcess: () => {
          let wireIdle = true
          let resolveWireIdle: (() => void) | undefined
          let promptCount = 0
          const proc = createMockAcpProcess<{ prompts: any[]; cancels: number }>((p) => ({
            prompts: [],
            cancels: 0,
            prompt: (sessionId, prompt, signal) => {
              const idx = ++promptCount
              ;(p as any).prompts.push({ sessionId, prompt })
              inflightPrompts++
              maxConcurrentPrompts = Math.max(maxConcurrentPrompts, inflightPrompts)
              wireIdle = false
              return new Promise((resolve, reject) => {
                if (idx === 1) {
                  const onAbort = () => {
                    const err = new Error("ACP request aborted") as any
                    err.name = "AbortError"
                    reject(err)
                    setTimeout(() => {
                      p.onUpdate?.({
                        update: { sessionUpdate: "agent_message_chunk", content: { text: "STALE_TURN_1" } },
                      })
                      inflightPrompts--
                      wireIdle = true
                      resolveWireIdle?.()
                      resolveWireIdle = undefined
                    }, 35)
                  }
                  if (signal?.aborted) onAbort()
                  else signal?.addEventListener("abort", onAbort, { once: true })
                } else {
                  setTimeout(() => {
                    p.onUpdate?.({
                      update: { sessionUpdate: "agent_message_chunk", content: { text: "FRESH_TURN_2" } },
                    })
                    inflightPrompts--
                    wireIdle = true
                    resolveWireIdle?.()
                    resolve({ stopReason: "end_turn" })
                  }, 15)
                }
              })
            },
            notify: (method) => {
              if (method === "session/cancel") (p as any).cancels++
            },
            waitForIdle: async (timeoutMs = 500) => {
              if (wireIdle) return true
              return await new Promise<boolean>((resolve) => {
                const timer = setTimeout(() => resolve(false), timeoutMs)
                resolveWireIdle = () => {
                  clearTimeout(timer)
                  resolve(true)
                }
              })
            },
          }))
          procs.push(proc)
          return proc
        },
      },
    )

    const headers = { "x-opencode-session-id": "ses_overlap" }
    const turn1 = await bridge.doStream("gemini-4-carbon", {
      headers,
      prompt: [{ role: "user", content: [{ type: "text", text: "first" }] }],
    })
    await new Promise((r) => setTimeout(r, 5))

    const turn2 = await bridge.doStream("gemini-4-carbon", {
      headers,
      prompt: [{ role: "user", content: [{ type: "text", text: "second" }] }],
    })

    const [chunks1, chunks2] = await Promise.all([readAllChunks(turn1.stream), readAllChunks(turn2.stream)])
    assert.equal(maxConcurrentPrompts, 1)
    assert.equal(procs.length, 1)
    assert.ok(procs[0].cancels >= 1)
    assert.equal(procs[0].prompts.length, 2)

    const finish1 = chunks1.find((c) => c.type === "finish")
    assert.equal(finish1?.finishReason?.raw, "cancelled")

    const text2 = chunks2
      .filter((c) => c.type === "text-delta")
      .map((c) => c.delta)
      .join("")
    assert.equal(text2, "FRESH_TURN_2")
    assert.equal(chunks2.find((c) => c.type === "finish")?.finishReason?.raw, "end_turn")

    await bridge.disposeAll()
  })

  it("supersedes queued turns on rapid triple overlap and serializes cold startup", async () => {
    const storage = createTestStorage()
    let spawnCount = 0
    const promptsSent: string[] = []
    let releaseInit!: () => void

    const bridge = new Bridge(
      {
        storage,
        session: {
          get: async () => ({ location: { directory: process.cwd() } }),
        },
      },
      process.cwd(),
      () => undefined,
      {
        cancelDrainTimeoutMs: 300,
        createProcess: () => {
          spawnCount++
          return createMockAcpProcess((proc) => ({
            initialize: () =>
              new Promise((resolve) => {
                releaseInit = () => resolve({})
              }),
            newSession: async () => ({ sessionId: "acp_cold" }),
            prompt: async (_sid, blocks) => {
              const firstText = blocks.find((b) => b.type === "text")
              promptsSent.push(firstText && firstText.type === "text" ? firstText.text : "")
              proc.onUpdate?.({
                update: { sessionUpdate: "agent_message_chunk", content: { text: "WINNER" } },
              })
              return { stopReason: "end_turn" }
            },
          }))
        },
      },
    )

    const headers = { "x-opencode-session-id": "ses_triple" }
    const p1 = bridge.doStream("gemini-4-carbon", {
      headers,
      prompt: [{ role: "user", content: [{ type: "text", text: "msg1" }] }],
    })
    await new Promise((r) => setTimeout(r, 5))
    const p2 = bridge.doStream("gemini-4-carbon", {
      headers,
      prompt: [{ role: "user", content: [{ type: "text", text: "msg2" }] }],
    })
    const p3 = bridge.doStream("gemini-4-carbon", {
      headers,
      prompt: [{ role: "user", content: [{ type: "text", text: "msg3" }] }],
    })

    releaseInit()
    const [r1, r2, r3] = await Promise.all([p1, p2, p3])
    const [c1, c2, c3] = await Promise.all([
      readAllChunks(r1.stream),
      readAllChunks(r2.stream),
      readAllChunks(r3.stream),
    ])

    assert.equal(spawnCount, 1)
    assert.deepEqual(promptsSent, ["msg3"])
    assert.equal(c1.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
    assert.equal(c2.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
    assert.equal(
      c3.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""),
      "WINNER",
    )

    await bridge.disposeAll()
  })

  it("recycles a stuck process when cancel drain times out and resumes on a fresh process", async () => {
    const storage = createTestStorage()
    const events: string[] = []
    let procIndex = 0

    const bridge = new Bridge(
      {
        storage,
        session: {
          get: async () => ({ location: { directory: process.cwd() } }),
        },
      },
      process.cwd(),
      () => undefined,
      {
        cancelDrainTimeoutMs: 40,
        createProcess: () => {
          const myIndex = ++procIndex
          return createMockAcpProcess((proc) => ({
            newSession: async () => {
              events.push(`p${myIndex}:new`)
              return { sessionId: "acp_sticky" }
            },
            resumeSession: async (id) => {
              events.push(`p${myIndex}:resume:${id}`)
              return { sessionId: id }
            },
            prompt: async (_sid, _blocks, signal) => {
              events.push(`p${myIndex}:prompt`)
              if (myIndex === 1) {
                return await new Promise((_resolve, reject) => {
                  signal?.addEventListener("abort", () => {
                    const err = new Error("ACP request aborted") as any
                    err.name = "AbortError"
                    reject(err)
                  })
                })
              }
              proc.onUpdate?.({
                update: { sessionUpdate: "agent_message_chunk", content: { text: "RESUMED_OK" } },
              })
              return { stopReason: "end_turn" }
            },
            waitForIdle: async () => myIndex !== 1,
            dispose: async () => {
              events.push(`p${myIndex}:dispose`)
            },
          }))
        },
      },
    )

    const headers = { "x-opencode-session-id": "ses_recycle" }
    const turn1 = await bridge.doStream("gemini-4-carbon", {
      headers,
      prompt: [{ role: "user", content: [{ type: "text", text: "hang" }] }],
    })
    await new Promise((r) => setTimeout(r, 5))

    const turn2 = await bridge.doStream("gemini-4-carbon", {
      headers,
      prompt: [{ role: "user", content: [{ type: "text", text: "recover" }] }],
    })
    const [c1, c2] = await Promise.all([readAllChunks(turn1.stream), readAllChunks(turn2.stream)])

    assert.equal(c1.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
    assert.equal(
      c2.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""),
      "RESUMED_OK",
    )
    assert.deepEqual(events, [
      "p1:new",
      "p1:prompt",
      "p1:dispose",
      "p2:resume:acp_sticky",
      "p2:prompt",
    ])

    await bridge.disposeAll()
  })

  it("stages inline PDFs for doStream and cleans up staged directory on disposeSession", async () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "bridge-stage-test-"))
    const storage = createTestStorage()
    const capturedBlocks: any[] = []
    let stagedFilePath = ""

    const bridge = new Bridge(
      {
        storage,
        session: {
          get: async () => ({ location: { directory: process.cwd() } }),
        },
      },
      process.cwd(),
      () => undefined,
      {
        stageRootDir: tmpRoot,
        createProcess: () =>
          createMockAcpProcess({
            newSession: async () => ({ sessionId: "acp_pdf" }),
            prompt: async (_sid, blocks) => {
              capturedBlocks.push(...blocks)
              const link = blocks.find((b) => b.type === "resource_link")
              if (link && link.type === "resource_link") {
                stagedFilePath = resolveLocalFilePath(link.uri) ?? ""
              }
              return { stopReason: "end_turn" }
            },
          }),
      },
    )

    try {
      const pdfBytes = Buffer.from("%PDF-1.4\n%test\n", "utf8")
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_pdf" },
        prompt: [
          {
            role: "user",
            content: [
              { type: "text", text: "Read this PDF" },
              { type: "file", mediaType: "application/pdf", filename: "handout.pdf", data: pdfBytes },
            ],
          },
        ],
      })
      await readAllChunks(res.stream)

      assert.equal(capturedBlocks[1]?.type, "resource_link")
      assert.ok(stagedFilePath.startsWith(tmpRoot))
      assert.equal(fs.existsSync(stagedFilePath), true)
      assert.deepEqual(fs.readFileSync(stagedFilePath), pdfBytes)

      const state = bridge.sessions.get("ses_pdf")!
      const stagedDir = state.stagedDir!
      await bridge.disposeSession(state)
      assert.equal(fs.existsSync(stagedDir), false)
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true })
    }
  })

  it("resolves model targets and skips thought_level config calls when a model has no variants", async () => {
    const fixedModel = {
      id: "model-fixed",
      name: "Fixed Model",
      family: "model-fixed",
      defaultAcpModelId: "model-fixed",
      variants: [],
    }
    const tieredModel = {
      id: "model-tiered",
      name: "Tiered Model",
      family: "model-tiered",
      defaultAcpModelId: "model-tiered-high",
      variants: [
        { id: "low", acpModelId: "model-tiered-low" },
        { id: "high", acpModelId: "model-tiered-high" },
      ],
    }

    assert.deepEqual(resolveModelTarget(fixedModel, "default"), { acpModelId: "model-fixed", thoughtLevel: undefined })
    assert.deepEqual(resolveModelTarget(fixedModel, "high"), { acpModelId: "model-fixed", thoughtLevel: undefined })
    assert.deepEqual(resolveModelTarget(tieredModel, "default"), { acpModelId: "model-tiered-high", thoughtLevel: "high" })
    assert.deepEqual(resolveModelTarget(tieredModel, "low"), { acpModelId: "model-tiered-low", thoughtLevel: "low" })

    const setModelCalls: Array<[string, string]> = []
    const setConfigCalls: Array<[string, string, string]> = []
    const bridge = new Bridge(
      { storage: createTestStorage(), session: { get: async () => ({ location: { directory: process.cwd() } }) } },
      process.cwd(),
      () => undefined,
      {
        createProcess: () =>
          createMockAcpProcess({
            newSession: async () => ({ sessionId: "acp_var" }),
            setModel: async (sid, modelId) => {
              setModelCalls.push([sid, modelId])
              return {}
            },
            setConfigOption: async (sid, configId, value) => {
              setConfigCalls.push([sid, configId, value])
              return {}
            },
          }),
      },
    )
    bridge.catalog = [fixedModel, tieredModel]

    try {
      for (const [modelId, variant] of [
        ["model-fixed", "default"],
        ["model-fixed", "high"],
        ["model-tiered", "low"],
      ]) {
        const res = await bridge.doStream(modelId, {
          headers: { "x-opencode-session-id": "ses_var", "x-opencode-variant": variant },
          prompt: [{ role: "user", content: [{ type: "text", text: "ping" }] }],
        })
        await readAllChunks(res.stream)
      }

      assert.deepEqual(setModelCalls, [
        ["acp_var", "model-fixed"],
        ["acp_var", "model-tiered-low"],
      ])
      assert.deepEqual(setConfigCalls, [["acp_var", "thought_level", "low"]])
    } finally {
      await bridge.disposeAll()
    }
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

describe("Bridge permissions and Plan agent mode", () => {
  it("routes requests to native OpenCode actions, enforces sequential external_directory gating, and handles Tool.Error denials quietly", async () => {
    const cwd = "C:\\Users\\test\\repo-perm-test"
    const externalFile = "C:\\Users\\test\\outside-perm-test\\secret.txt"
    const externalGlob = "C:/Users/test/outside-perm-test/*"
    const assertCalls: any[] = []
    const replies: Array<{ id: string | number; result: any }> = []
    const loggedErrors: any[] = []
    const origConsoleError = console.error
    console.error = (...args: any[]) => {
      loggedErrors.push(args)
    }

    const bridge = new Bridge(
      {
        storage: createTestStorage(),
        agent: {
          get: async ({ agentID }: any) => ({
            data: {
              id: agentID,
              permissions:
                agentID === "plan"
                  ? [{ action: "edit", resource: "*", effect: "deny" }]
                  : [
                      { action: "*", resource: "*", effect: "allow" },
                      { action: "shell", resource: "rm *", effect: "deny" },
                    ],
            },
          }),
        },
        session: {
          get: async () => ({ location: { directory: cwd } }),
        },
        permission: {
          assert: async (input: any) => {
            assertCalls.push(input)
            if (input.action === "external_directory" && input.resources.includes(externalGlob)) {
              const inner = new Error("Use workspace files only") as any
              inner._tag = "Permission.CorrectedError"
              const wrapped = new Error("Use workspace files only") as any
              wrapped.name = "Tool.Error"
              wrapped.error = inner
              throw wrapped
            }
          },
        },
      },
      cwd,
      () => undefined,
      {
        createProcess: () =>
          createMockAcpProcess((proc) => ({
            newSession: async () => ({ sessionId: "acp_perm", modes: { currentModeId: "default" } }),
            replyResult: (id, result) => {
              replies.push({ id, result })
            },
            prompt: async () => {
              const options = [
                { optionId: "allow", name: "Allow", kind: "allow_once" },
                { optionId: "deny", name: "Deny", kind: "reject_once" },
              ]
              proc.onServerRequest?.({
                id: 1,
                method: "session/request_permission",
                params: {
                  toolCall: {
                    kind: "execute",
                    name: "run_command",
                    title: "git status --short",
                    rawInput: { CommandLine: "git status --short" },
                  },
                  options,
                },
              })
              proc.onServerRequest?.({
                id: 2,
                method: "session/request_permission",
                params: {
                  toolCall: {
                    kind: "edit",
                    name: "write_file",
                    title: "File src/app.ts",
                    locations: [{ path: "/C:/Users/test/repo-perm-test/src/app.ts" }],
                  },
                  options,
                },
              })
              proc.onServerRequest?.({
                id: 3,
                method: "session/request_permission",
                params: {
                  toolCall: {
                    kind: "execute",
                    name: "run_command",
                    title: "rm -rf dist",
                    rawInput: { CommandLine: "rm -rf dist" },
                  },
                  options,
                },
              })
              // Opaque shell command while live agent rules include `shell: rm *: deny` -> immediate deny without prompting.
              proc.onServerRequest?.({
                id: 4,
                method: "session/request_permission",
                params: {
                  toolCall: {
                    kind: "execute",
                    name: "run_command",
                    title: "git status $(whoami)",
                    rawInput: { CommandLine: "git status $(whoami)" },
                  },
                  options,
                },
              })
              // External edit rejected on external_directory with Tool.Error(CorrectedError) -> short-circuits edit and logs no error.
              proc.onServerRequest?.({
                id: 5,
                method: "session/request_permission",
                params: {
                  toolCall: {
                    kind: "edit",
                    name: "write_file",
                    title: "External edit",
                    locations: [{ path: externalFile }],
                  },
                  options,
                },
              })
              // Delete maps to edit without save.
              proc.onServerRequest?.({
                id: 6,
                method: "session/request_permission",
                params: {
                  toolCall: {
                    kind: "delete",
                    name: "delete_file",
                    title: "Delete file",
                    locations: [{ path: "/C:/Users/test/repo-perm-test/tmp.txt" }],
                  },
                  options,
                },
              })
              await new Promise((r) => setTimeout(r, 30))
              return { stopReason: "end_turn" }
            },
          })),
      },
    )

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_perm", "x-opencode-agent": "build" },
        prompt: [{ role: "user", content: [{ type: "text", text: "test permissions" }] }],
      })
      await readAllChunks(res.stream)

      assert.equal(assertCalls.length, 5)
      assert.equal(assertCalls[0].action, "shell")
      assert.deepEqual(assertCalls[0].resources, ["git status --short"])
      assert.deepEqual(assertCalls[0].save, ["git status *"])

      assert.equal(assertCalls[1].action, "edit")
      assert.deepEqual(assertCalls[1].resources, ["src/app.ts"])
      assert.deepEqual(assertCalls[1].save, ["*"])

      assert.equal(assertCalls[2].action, "shell")
      assert.deepEqual(assertCalls[2].resources, ["rm -rf dist"])
      assert.equal("save" in assertCalls[2], false)

      assert.equal(assertCalls[3].action, "external_directory")
      assert.deepEqual(assertCalls[3].resources, [externalGlob])

      assert.equal(assertCalls[4].action, "edit")
      assert.deepEqual(assertCalls[4].resources, ["tmp.txt"])
      assert.equal("save" in assertCalls[4], false)

      assert.deepEqual(replies, [
        { id: 1, result: { outcome: { outcome: "selected", optionId: "allow" } } },
        { id: 2, result: { outcome: { outcome: "selected", optionId: "allow" } } },
        { id: 3, result: { outcome: { outcome: "selected", optionId: "allow" } } },
        { id: 4, result: { outcome: { outcome: "selected", optionId: "deny" } } },
        { id: 5, result: { outcome: { outcome: "selected", optionId: "deny" } } },
        { id: 6, result: { outcome: { outcome: "selected", optionId: "allow" } } },
      ])
      assert.equal(loggedErrors.length, 0)
    } finally {
      console.error = origConsoleError
      await bridge.disposeAll()
    }
  })

  it("enforces default mode when newSession omits currentModeId, blocks switch_mode in plan, and syncs across mode drift and process recycles", async () => {
    const storage = createTestStorage()
    const setModeCalls: Array<[number, string, string]> = []
    const setConfigCalls: Array<[number, string, string, string]> = []
    const assertCalls: any[] = []
    const planReplies: any[] = []
    let procIndex = 0
    let failSetModeOnce = true

    const bridge = new Bridge(
      {
        storage,
        session: {
          get: async () => ({ location: { directory: process.cwd() } }),
        },
        permission: {
          assert: async (input: any) => {
            assertCalls.push(input)
          },
        },
      },
      process.cwd(),
      () => undefined,
      {
        cancelDrainTimeoutMs: 40,
        createProcess: () => {
          const myProc = ++procIndex
          return createMockAcpProcess((proc) => ({
            // Intentionally omit `modes` on proc 1 to verify we never assume "default".
            newSession: async () => ({ sessionId: "acp_mode_1" }),
            resumeSession: async (id) => ({ sessionId: id, modes: { currentModeId: "default" } }),
            setMode: async (sid, modeId) => {
              setModeCalls.push([myProc, sid, modeId])
              if (failSetModeOnce) {
                failSetModeOnce = false
                throw new Error("set_mode unsupported")
              }
              return {}
            },
            setConfigOption: async (sid, configId, value) => {
              setConfigCalls.push([myProc, sid, configId, value])
              return {}
            },
            replyResult: (id, result) => {
              planReplies.push({ id, result })
            },
            prompt: async (_sid, blocks, signal) => {
              const firstText = blocks.find((b) => b.type === "text")
              const text = firstText && firstText.type === "text" ? firstText.text : ""
              if (text === "switch-in-plan") {
                proc.onServerRequest?.({
                  id: 99,
                  method: "session/request_permission",
                  params: {
                    toolCall: { kind: "switch_mode", title: "Exit plan mode", rawInput: { mode: "default" } },
                    options: [
                      { optionId: "allow", name: "Allow", kind: "allow_once" },
                      { optionId: "deny", name: "Deny", kind: "reject_once" },
                    ],
                  },
                })
                await new Promise((r) => setTimeout(r, 10))
              }
              if (text === "drift-mode") {
                proc.onUpdate?.({ update: { sessionUpdate: "current_mode_update", currentModeId: "default" } })
              }
              if (text === "drift-config-mode") {
                proc.onUpdate?.({ update: { sessionUpdate: "config_option_update", configId: "mode", value: "default" } })
              }
              if (text === "drift-config-options") {
                proc.onUpdate?.({
                  update: {
                    sessionUpdate: "config_option_update",
                    configOptions: [
                      { id: "model", currentValue: "m1" },
                      { id: "mode", currentValue: "auto" },
                    ],
                  },
                })
              }
              if (text === "hang-in-plan") {
                return await new Promise((_resolve, reject) => {
                  signal?.addEventListener("abort", () => {
                    const err = new Error("ACP request aborted") as any
                    err.name = "AbortError"
                    reject(err)
                  })
                })
              }
              return { stopReason: "end_turn" }
            },
            waitForIdle: async () => !(myProc === 1 && procIndex === 1 && setModeCalls.length >= 6),
          }))
        },
      },
    )

    try {
      // 1. Build turn when newSession omitted currentModeId: explicitly calls setMode("default"); fails once -> falls back to setConfigOption.
      const t0 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_mode", "x-opencode-agent": "build" },
        prompt: [{ role: "user", content: [{ type: "text", text: "build init" }] }],
      })
      await readAllChunks(t0.stream)

      // 2. Plan turn: switches to "plan" and immediately blocks switch_mode without prompting OpenCode.
      const t1 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_mode", "x-opencode-agent": "plan" },
        prompt: [{ role: "user", content: [{ type: "text", text: "switch-in-plan" }] }],
      })
      await readAllChunks(t1.stream)
      assert.equal(assertCalls.length, 0)
      assert.deepEqual(planReplies, [{ id: 99, result: { outcome: { outcome: "selected", optionId: "deny" } } }])

      // 3. Second consecutive plan turn -> skips redundant setMode; emits current_mode_update back to default.
      const t2 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_mode", "x-opencode-agent": "plan" },
        prompt: [{ role: "user", content: [{ type: "text", text: "drift-mode" }] }],
      })
      await readAllChunks(t2.stream)

      // 4. Third plan turn -> re-applies "plan"; emits flat config_option_update drift to "default".
      const t3 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_mode", "x-opencode-agent": "plan" },
        prompt: [{ role: "user", content: [{ type: "text", text: "drift-config-mode" }] }],
      })
      await readAllChunks(t3.stream)

      // 5. Fourth plan turn -> re-applies "plan"; emits configOptions array drift to "auto".
      const t3b = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_mode", "x-opencode-agent": "plan" },
        prompt: [{ role: "user", content: [{ type: "text", text: "drift-config-options" }] }],
      })
      await readAllChunks(t3b.stream)

      // 6. Switch to build -> re-applies "default" because configOptions drifted lastModeId to "auto".
      const t4 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_mode", "x-opencode-agent": "build" },
        prompt: [{ role: "user", content: [{ type: "text", text: "build 1" }] }],
      })
      await readAllChunks(t4.stream)

      // 7. Switch to plan and hang, then recycle process -> fresh proc resumes in default, re-applies plan.
      const t5 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_mode", "x-opencode-agent": "plan" },
        prompt: [{ role: "user", content: [{ type: "text", text: "hang-in-plan" }] }],
      })
      await new Promise((r) => setTimeout(r, 10))
      const t6 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_mode", "x-opencode-agent": "plan" },
        prompt: [{ role: "user", content: [{ type: "text", text: "recover-plan" }] }],
      })
      await Promise.all([readAllChunks(t5.stream), readAllChunks(t6.stream)])

      assert.deepEqual(setModeCalls, [
        [1, "acp_mode_1", "default"],
        [1, "acp_mode_1", "plan"],
        [1, "acp_mode_1", "plan"],
        [1, "acp_mode_1", "plan"],
        [1, "acp_mode_1", "default"],
        [1, "acp_mode_1", "plan"],
        [2, "acp_mode_1", "plan"],
      ])
      assert.deepEqual(setConfigCalls, [[1, "acp_mode_1", "mode", "default"]])
    } finally {
      await bridge.disposeAll()
    }
  })
})

function msg(role: string, text: string, id?: string) {
  return { ...(id ? { id } : {}), role, content: [{ type: "text", text }] }
}

function createDeferred() {
  let resolve!: () => void
  const promise = new Promise<void>((r) => {
    resolve = r
  })
  return { promise, resolve }
}

function assertWrappedPrompt(
  text: string,
  tag: "prior_conversation" | "intervening_conversation",
  tail: string,
) {
  assert.ok(text.startsWith(`<${tag}>\n`), `expected <${tag}> prefix`)
  assert.ok(text.endsWith(`</${tag}>\n\n${tail}`), `expected </${tag}> suffix ending with ${tail}`)
}

function createHistoryBridge(options?: {
  storage?: ReturnType<typeof createTestStorage>
  failResume?: boolean
  onSetMode?: (modeId: string, callIndex: number) => Promise<void> | void
  shouldRejectPrompt?: (callIndex: number) => boolean
  onPrompt?: (callIndex: number, signal?: AbortSignal) => Promise<{ stopReason: string } | void> | void
}) {
  const storage = options?.storage ?? createTestStorage()
  const sent: Array<{ sessionId: string; text: string }> = []
  const counts = { newSession: 0, resumeSession: 0, prompt: 0, setMode: 0 }

  const bridge = new Bridge(
    {
      storage,
      session: {
        get: async () => ({ location: { directory: process.cwd() } }),
      },
    },
    process.cwd(),
    () => undefined,
    {
      createProcess: () =>
        createMockAcpProcess({
          newSession: async () => ({ sessionId: `acp_${++counts.newSession}` }),
          resumeSession: async (id) => {
            counts.resumeSession++
            if (options?.failResume) throw new Error("missing session")
            return { sessionId: id }
          },
          setMode: async (_sid, modeId) => {
            counts.setMode++
            await options?.onSetMode?.(modeId, counts.setMode)
            return {}
          },
          prompt: async (sid, blocks, signal) => {
            counts.prompt++
            if (options?.shouldRejectPrompt?.(counts.prompt)) {
              throw new Error("transient prompt failure")
            }
            sent.push({ sessionId: sid, text: String((blocks[0] as any)?.text ?? "") })
            const customResult = await options?.onPrompt?.(counts.prompt, signal)
            return customResult ?? { stopReason: "end_turn" }
          },
        }),
    },
  )

  const runTurn = async (
    sessionId: string,
    prompt: any[],
    turnOpts?: { model?: string; agent?: string; abortSignal?: AbortSignal; recordContext?: boolean },
  ) => {
    if (turnOpts?.recordContext) {
      bridge.recordPendingContext(sessionId, prompt, [])
    }
    const headers: Record<string, string> = { "x-opencode-session-id": sessionId }
    if (turnOpts?.agent) headers["x-opencode-agent"] = turnOpts.agent
    const res = await bridge.doStream(turnOpts?.model ?? "gemini-4-carbon", {
      headers,
      prompt,
      ...(turnOpts?.abortSignal ? { abortSignal: turnOpts.abortSignal } : {}),
    })
    return readAllChunks(res.stream)
  }

  return { bridge, storage, sent, counts, runTurn }
}

describe("Bridge history seeding and provider round-trip sync", () => {
  it("seeds prior history once on fresh newSession and not on follow-up turns", async () => {
    const { bridge, sent, counts, runTurn } = createHistoryBridge()
    try {
      await runTurn("ses_btw", [
        msg("user", "Main Q"),
        msg("assistant", "Main A"),
        msg("user", "Side question?"),
      ])
      await runTurn("ses_btw", [
        msg("user", "Main Q"),
        msg("assistant", "Main A"),
        msg("user", "Side question?"),
        msg("assistant", "Side answer"),
        msg("user", "Follow-up"),
      ])

      assert.equal(counts.newSession, 1)
      assert.equal(sent.length, 2)
      assertWrappedPrompt(sent[0]!.text, "prior_conversation", "Side question?")
      assert.equal(sent[1]!.text, "Follow-up")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("skips history seeding when resumeSession succeeds", async () => {
    const storage = createTestStorage()
    await storage.set("antigravity-acp:session:ses_existing", "acp_resumed")
    const { bridge, sent, counts, runTurn } = createHistoryBridge({ storage })
    try {
      await runTurn("ses_existing", [
        msg("user", "Old Q"),
        msg("assistant", "Old A"),
        msg("user", "Next Q"),
      ])

      assert.equal(counts.resumeSession, 1)
      assert.equal(counts.newSession, 0)
      assert.equal(sent.length, 1)
      assert.equal(sent[0]!.sessionId, "acp_resumed")
      assert.equal(sent[0]!.text, "Next Q")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("seeds prior history when resumeSession fails and falls back to newSession", async () => {
    const storage = createTestStorage()
    await storage.set("antigravity-acp:session:ses_fallback", "acp_gone")
    const { bridge, sent, counts, runTurn } = createHistoryBridge({ storage, failResume: true })
    try {
      await runTurn("ses_fallback", [
        msg("user", "Earlier Q"),
        msg("assistant", "Earlier A"),
        msg("user", "Resumed prompt"),
      ])

      assert.equal(counts.resumeSession, 1)
      assert.equal(counts.newSession, 1)
      assert.equal(sent.length, 1)
      assertWrappedPrompt(sent[0]!.text, "prior_conversation", "Resumed prompt")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("preserves needsHistorySeed when cancelled before prompt dispatches", async () => {
    const entered = createDeferred()
    const release = createDeferred()
    const { bridge, sent, counts, runTurn } = createHistoryBridge({
      onSetMode: async (_mode, call) => {
        if (call === 1) {
          entered.resolve()
          await release.promise
        }
      },
    })
    try {
      const ac = new AbortController()
      const t1 = runTurn(
        "ses_abort_seed",
        [msg("user", "Earlier Q"), msg("assistant", "Earlier A"), msg("user", "Aborted before prompt")],
        { abortSignal: ac.signal },
      )
      await entered.promise
      ac.abort()
      release.resolve()
      await t1

      await runTurn("ses_abort_seed", [
        msg("user", "Earlier Q"),
        msg("assistant", "Earlier A"),
        msg("user", "Retry turn"),
      ])

      assert.equal(counts.prompt, 1)
      assert.equal(sent.length, 1)
      assertWrappedPrompt(sent[0]!.text, "prior_conversation", "Retry turn")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("preserves needsHistorySeed when prompt rejects so retry still seeds", async () => {
    const { bridge, sent, counts, runTurn } = createHistoryBridge({
      shouldRejectPrompt: (call) => call === 1,
    })
    try {
      const errChunks = await runTurn("ses_reject_seed", [
        msg("user", "Earlier Q"),
        msg("assistant", "Earlier A"),
        msg("user", "Rejected turn"),
      ])
      assert.equal(errChunks.find((c) => c.type === "finish")?.finishReason?.raw, "error")

      await runTurn("ses_reject_seed", [
        msg("user", "Earlier Q"),
        msg("assistant", "Earlier A"),
        msg("user", "Rejected turn"),
        msg("user", "Retried after failure"),
      ])

      assert.equal(counts.prompt, 2)
      assert.equal(sent.length, 1)
      assertWrappedPrompt(sent[0]!.text, "prior_conversation", "Rejected turn\n\nRetried after failure")
      assert.equal((sent[0]!.text.match(/Rejected turn/g) ?? []).length, 1)
    } finally {
      await bridge.disposeAll()
    }
  })

  it("catches up intervening turns across a live provider round-trip without resetting acpSessionId", async () => {
    const { bridge, storage, sent, counts, runTurn } = createHistoryBridge()
    try {
      await runTurn("ses_rt", [msg("user", "Start in Antigravity", "u1")], { recordContext: true })

      const toolMsg = {
        id: "tool2",
        role: "tool",
        content: [{ type: "tool-result", toolName: "bash", output: { type: "text", value: "tests ok" } }],
      }
      const m3 = [
        msg("user", "Start in Antigravity", "u1"),
        msg("assistant", "ACP initial answer", "a1"),
        msg("user", "Switch to Claude for a check", "u2"),
        msg("assistant", "Running bash.", "a2"),
        toolMsg,
        msg("assistant", "Claude finished.", "a2b"),
        msg("user", "Back to Antigravity", "u3"),
      ]
      await runTurn("ses_rt", m3, { recordContext: true })

      const m4 = [...m3, msg("assistant", "ACP caught up.", "a3"), msg("user", "Follow-up", "u4")]
      await runTurn("ses_rt", m4, { recordContext: true })

      assert.equal(counts.newSession, 1)
      assert.equal(sent.length, 3)
      assert.deepEqual(
        sent.map((p) => p.sessionId),
        ["acp_1", "acp_1", "acp_1"],
      )
      assert.equal(sent[0]!.text, "Start in Antigravity")
      assertWrappedPrompt(sent[1]!.text, "intervening_conversation", "Back to Antigravity")
      assert.ok(sent[1]!.text.includes("Switch to Claude for a check"))
      assert.ok(sent[1]!.text.includes("tests ok"))
      assert.equal(sent[1]!.text.includes("ACP initial answer"), false)
      assert.equal(sent[2]!.text, "Follow-up")
      assert.equal((await storage.get("antigravity-acp:session:ses_rt"))?.lastSyncedUserId, "u4")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("catches up intervening turns across bridge restart using persisted lastSyncedUserId", async () => {
    const storage = createTestStorage()
    await storage.set("antigravity-acp:session:ses_restart", {
      sessionId: "acp_saved",
      lastSyncedUserId: "u2",
    })
    const { bridge, sent, counts, runTurn } = createHistoryBridge({ storage })
    try {
      await runTurn(
        "ses_restart",
        [
          msg("user", "Old ACP turn", "u1"),
          msg("assistant", "Old ACP reply", "a1"),
          msg("user", "Last synced ACP turn", "u2"),
          msg("assistant", "Last synced reply", "a2"),
          msg("user", "Another provider turn", "u3"),
          msg("assistant", "Another provider answer", "a3"),
          msg("user", "Return after restart", "u4"),
        ],
        { recordContext: true },
      )

      assert.equal(counts.newSession, 0)
      assert.equal(counts.resumeSession, 1)
      assert.equal(sent.length, 1)
      assert.equal(sent[0]!.sessionId, "acp_saved")
      assertWrappedPrompt(sent[0]!.text, "intervening_conversation", "Return after restart")
      assert.ok(sent[0]!.text.includes("Another provider turn"))
      assert.equal(sent[0]!.text.includes("Old ACP turn"), false)
      assert.equal((await storage.get("antigravity-acp:session:ses_restart"))?.lastSyncedUserId, "u4")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("preserves lastSyncedUserId when a round-trip turn aborts before prompt dispatches", async () => {
    const entered = createDeferred()
    const release = createDeferred()
    const { bridge, sent, counts, runTurn } = createHistoryBridge({
      onSetMode: async (mode) => {
        if (mode === "plan") {
          entered.resolve()
          await release.promise
        }
      },
    })
    try {
      await runTurn("ses_rt_abort", [msg("user", "Initial", "u1")], { recordContext: true })

      const ac = new AbortController()
      const t2 = runTurn(
        "ses_rt_abort",
        [
          msg("user", "Initial", "u1"),
          msg("assistant", "Reply 1", "a1"),
          msg("user", "Other Q", "u2"),
          msg("assistant", "Other A", "a2"),
          msg("user", "Aborted return", "u3"),
        ],
        { agent: "plan", abortSignal: ac.signal, recordContext: true },
      )
      await entered.promise
      ac.abort()
      release.resolve()
      await t2

      await runTurn(
        "ses_rt_abort",
        [
          msg("user", "Initial", "u1"),
          msg("assistant", "Reply 1", "a1"),
          msg("user", "Other Q", "u2"),
          msg("assistant", "Other A", "a2"),
          msg("user", "Retried return", "u3_retry"),
        ],
        { recordContext: true },
      )

      assert.equal(counts.prompt, 2)
      assert.equal(sent.length, 2)
      assertWrappedPrompt(sent[1]!.text, "intervening_conversation", "Retried return")
      assert.ok(sent[1]!.text.includes("Other Q"))
    } finally {
      await bridge.disposeAll()
    }
  })

  it("preserves lastSyncedUserId in memory and storage when a round-trip prompt rejects", async () => {
    const storage = createTestStorage()
    await storage.set("antigravity-acp:session:ses_rt_reject", {
      sessionId: "acp_saved",
      lastSyncedUserId: "u1",
    })
    const { bridge, sent, counts, runTurn } = createHistoryBridge({
      storage,
      shouldRejectPrompt: (call) => call === 1,
    })
    try {
      const failedChunks = await runTurn(
        "ses_rt_reject",
        [
          msg("user", "Initial", "u1"),
          msg("assistant", "ACP reply", "a1"),
          msg("user", "Claude turn", "u2"),
          msg("assistant", "Claude answer", "a2"),
          msg("user", "Failing return", "u3_fail"),
        ],
        { recordContext: true },
      )
      assert.equal(failedChunks.find((c) => c.type === "finish")?.finishReason?.raw, "error")
      assert.equal((await storage.get("antigravity-acp:session:ses_rt_reject"))?.lastSyncedUserId, "u1")

      await runTurn(
        "ses_rt_reject",
        [
          msg("user", "Initial", "u1"),
          msg("assistant", "ACP reply", "a1"),
          msg("user", "Claude turn", "u2"),
          msg("assistant", "Claude answer", "a2"),
          msg("user", "Failing return", "u3_fail"),
          msg("user", "Retried return", "u3_ok"),
        ],
        { recordContext: true },
      )

      assert.equal(counts.prompt, 2)
      assert.equal(sent.length, 1)
      assert.equal((await storage.get("antigravity-acp:session:ses_rt_reject"))?.lastSyncedUserId, "u3_ok")
      assertWrappedPrompt(sent[0]!.text, "intervening_conversation", "Failing return\n\nRetried return")
      assert.ok(sent[0]!.text.includes("Claude turn"))
      assert.equal((sent[0]!.text.match(/Failing return/g) ?? []).length, 1)
    } finally {
      await bridge.disposeAll()
    }
  })

  it("passes model-scaled contextLimit budget into history seeding", async () => {
    const { bridge, sent, runTurn } = createHistoryBridge()
    bridge.recordModelContextLimit("claude-sonnet-5-5", 200_000)
    bridge.recordModelContextLimit("gemini-4-carbon", 1_048_576)
    const bigHistory = [
      msg("user", "Goal start"),
      msg("assistant", "M".repeat(220_000)),
      msg("assistant", "Recent conclusion"),
      msg("user", "Fork question?"),
    ]
    try {
      await runTurn("ses_200k", bigHistory, { model: "claude-sonnet-5-5" })
      await runTurn("ses_1m", bigHistory, { model: "gemini-4-carbon" })

      assert.equal(sent.length, 2)
      assert.ok(sent[0]!.text.length < 200_000)
      assert.ok(sent[1]!.text.length > 220_000)
    } finally {
      await bridge.disposeAll()
    }
  })

  it("advances sync state when a delivered prompt returns cancelled after abort", async () => {
    const entered1 = createDeferred()
    const release1 = createDeferred()
    const entered2 = createDeferred()
    const release2 = createDeferred()
    const { bridge, storage, sent, counts, runTurn } = createHistoryBridge({
      onPrompt: async (call) => {
        if (call === 1) {
          entered1.resolve()
          await release1.promise
          return { stopReason: "cancelled" }
        }
        if (call === 2) {
          entered2.resolve()
          await release2.promise
          return { stopReason: "cancelled" }
        }
      },
    })
    try {
      const ac1 = new AbortController()
      const t1 = runTurn(
        "ses_cancel_delivered",
        [msg("user", "Earlier Q", "u0"), msg("assistant", "Earlier A", "a0"), msg("user", "Seeded then cancelled", "u1")],
        { abortSignal: ac1.signal, recordContext: true },
      )
      await entered1.promise
      const turn1Done = bridge.sessions.get("ses_cancel_delivered")?.activeTurn?.done
      assert.ok(turn1Done)
      ac1.abort()
      release1.resolve()
      await Promise.all([t1, turn1Done])
      assert.equal((await storage.get("antigravity-acp:session:ses_cancel_delivered"))?.lastSyncedUserId, "u1")

      const ac2 = new AbortController()
      const t2 = runTurn(
        "ses_cancel_delivered",
        [
          msg("user", "Earlier Q", "u0"),
          msg("assistant", "Earlier A", "a0"),
          msg("user", "Seeded then cancelled", "u1"),
          msg("assistant", "Partial 1", "a1"),
          msg("user", "Second cancelled", "u2"),
        ],
        { abortSignal: ac2.signal, recordContext: true },
      )
      await entered2.promise
      const turn2Done = bridge.sessions.get("ses_cancel_delivered")?.activeTurn?.done
      assert.ok(turn2Done)
      ac2.abort()
      release2.resolve()
      await Promise.all([t2, turn2Done])
      assert.equal((await storage.get("antigravity-acp:session:ses_cancel_delivered"))?.lastSyncedUserId, "u2")

      await runTurn(
        "ses_cancel_delivered",
        [
          msg("user", "Earlier Q", "u0"),
          msg("assistant", "Earlier A", "a0"),
          msg("user", "Seeded then cancelled", "u1"),
          msg("assistant", "Partial 1", "a1"),
          msg("user", "Second cancelled", "u2"),
          msg("assistant", "Partial 2", "a2"),
          msg("user", "After cancels", "u3"),
        ],
        { recordContext: true },
      )

      assert.equal(counts.newSession, 1)
      assert.equal(sent.length, 3)
      assertWrappedPrompt(sent[0]!.text, "prior_conversation", "Seeded then cancelled")
      assert.equal(sent[1]!.text, "Second cancelled")
      assert.equal(sent[2]!.text, "After cancels")
      assert.equal((await storage.get("antigravity-acp:session:ses_cancel_delivered"))?.lastSyncedUserId, "u3")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("preserves pending history seed across bridge restart after failed first prompt", async () => {
    const storage = createTestStorage()

    const b1 = createHistoryBridge({
      storage,
      shouldRejectPrompt: (call) => call === 1,
    })
    try {
      const errChunks = await b1.runTurn("ses_restart_seed", [
        msg("user", "Earlier Q"),
        msg("assistant", "Earlier A"),
        msg("user", "Rejected turn"),
      ])
      assert.equal(errChunks.find((c) => c.type === "finish")?.finishReason?.raw, "error")
      assert.deepEqual(await storage.get("antigravity-acp:session:ses_restart_seed"), {
        sessionId: "acp_1",
        seeded: false,
      })
    } finally {
      await b1.bridge.disposeAll()
    }

    const b2 = createHistoryBridge({ storage })
    try {
      await b2.runTurn("ses_restart_seed", [
        msg("user", "Earlier Q"),
        msg("assistant", "Earlier A"),
        msg("user", "Rejected turn"),
        msg("user", "Retried after restart"),
      ])
      assert.equal(b2.counts.resumeSession, 1)
      assert.equal(b2.counts.newSession, 0)
      assert.equal(b2.sent.length, 1)
      assertWrappedPrompt(b2.sent[0]!.text, "prior_conversation", "Rejected turn\n\nRetried after restart")
      assert.deepEqual(await storage.get("antigravity-acp:session:ses_restart_seed"), {
        sessionId: "acp_1",
      })
    } finally {
      await b2.bridge.disposeAll()
    }

    const b3 = createHistoryBridge({ storage })
    try {
      await b3.runTurn("ses_restart_seed", [
        msg("user", "Earlier Q"),
        msg("assistant", "Earlier A"),
        msg("user", "Rejected turn"),
        msg("user", "Retried after restart"),
        msg("assistant", "Seeded reply"),
        msg("user", "Follow-up"),
      ])
      assert.equal(b3.counts.resumeSession, 1)
      assert.equal(b3.counts.newSession, 0)
      assert.equal(b3.sent[0]!.text, "Follow-up")
    } finally {
      await b3.bridge.disposeAll()
    }
  })

  it("preserves pending history seed when an unseeded process closes and resumes in-process", async () => {
    const { bridge, sent, counts, runTurn } = createHistoryBridge({
      shouldRejectPrompt: (call) => call === 1,
    })
    try {
      const errChunks = await runTurn("ses_recycle_seed", [
        msg("user", "Earlier Q"),
        msg("assistant", "Earlier A"),
        msg("user", "Rejected turn"),
      ])
      assert.equal(errChunks.find((c) => c.type === "finish")?.finishReason?.raw, "error")

      await bridge.sessions.get("ses_recycle_seed")?.proc?.dispose()

      await runTurn("ses_recycle_seed", [
        msg("user", "Earlier Q"),
        msg("assistant", "Earlier A"),
        msg("user", "Rejected turn"),
        msg("user", "Retried after recycle"),
      ])
      assert.equal(counts.newSession, 1)
      assert.equal(counts.resumeSession, 1)
      assert.equal(sent.length, 1)
      assertWrappedPrompt(sent[0]!.text, "prior_conversation", "Rejected turn\n\nRetried after recycle")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("strips inline binary payloads in recordPendingContext and clears pending context on pre-capture abort", async () => {
    const { bridge } = createHistoryBridge()
    try {
      const inputMessages = [
        {
          id: "u1",
          role: "user",
          content: [
            {
              type: "file",
              filename: "doc.pdf",
              mediaType: "application/pdf",
              data: new Uint8Array([37, 80, 68, 70]),
            },
            {
              type: "media",
              filename: "pic.png",
              media: { mediaType: "image/png", source: { type: "base64", data: "AAAA" } },
            },
          ],
        },
      ]

      bridge.recordPendingContext("ses_pending_strip", inputMessages, [
        { id: "file:///doc.pdf", provider: "local", mediaType: "application/pdf", filename: "doc.pdf" },
      ])

      // Original caller array must not be mutated.
      assert.equal("data" in inputMessages[0]!.content[0]!, true)
      assert.equal((inputMessages[0]!.content[1] as any).media.source.data, "AAAA")

      const stored = bridge.sessions.get("ses_pending_strip")?.pendingContextMessages
      assert.ok(stored)
      const storedFile = stored[0].content[0]
      const storedMedia = stored[0].content[1]
      assert.equal("data" in storedFile, false)
      assert.equal(storedFile.filename, "doc.pdf")
      assert.equal(storedFile.mediaType, "application/pdf")
      assert.equal("media" in storedMedia, false)
      assert.equal(storedMedia.filename, "pic.png")
      assert.equal(storedMedia.mediaType, "image/png")

      const ac = new AbortController()
      ac.abort()
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_pending_strip" },
        abortSignal: ac.signal,
        prompt: inputMessages,
      })
      await readAllChunks(res.stream)

      assert.equal(bridge.sessions.get("ses_pending_strip")?.pendingContextMessages, undefined)
      assert.equal(bridge.sessions.get("ses_pending_strip")?.pendingMediaRefs, undefined)
    } finally {
      await bridge.disposeAll()
    }
  })
})

function withTimeout<T>(promise: Promise<T>, label: string, timeoutMs = 2_000): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`Timed out after ${timeoutMs}ms waiting for ${label}`))
    }, timeoutMs)
    timer.unref?.()
    promise.then(
      (val) => {
        clearTimeout(timer)
        resolve(val)
      },
      (err) => {
        clearTimeout(timer)
        reject(err)
      },
    )
  })
}


// Question harness + elicitation suites below: extraction to a separate test
// file deferred until the form-polling slice touches this file next (shared
// helpers above are used by the earlier suites too).

/**
 * The common single-question schema (q1, sequential string consts) used by
 * elicitation scenarios. Structurally distinct schemas stay literal as
 * readable pins: multi-question/array shapes, reordered properties,
 * non-sequential consts, plain scalars; the fixture replay test uses the
 * captured trace object instead.
 */
function elicitationSchema(title: string, options: string[]): any {
  return {
    type: "object",
    properties: {
      q1: { type: "string", title, oneOf: options.map((t, i) => ({ const: String(i + 1), title: t })) },
    },
  }
}

type ScriptedFormConfig =
  | {
      type: "reply"
      answer: Record<string, unknown> | ((seq: number, input: any) => Record<string, unknown>)
      idPrefix?: string
    }
  | { type: "cancel"; idPrefix?: string }
  | { type: "pending"; id?: string; onCreate?: (input: any) => void }
  | { type: "throw"; error?: string }

type QuestionHarnessControls = {
  promptCalls: any[]
  promptTexts: string[]
  replies: Array<{ id: string | number; result: any }>
  errors: Array<{ id: string | number; code: number; message: string }>
  cancels: string[]
  createdForms: any[]
  cancelledForms: any[]
  resolveCancel?: () => void
  waitForReplies: (count?: number, timeoutMs?: number) => Promise<void>
  waitForErrors: (count?: number, timeoutMs?: number) => Promise<void>
  emitAskCall: (callId: string, questions: any[], opts?: { pending?: boolean }) => void
  emitToolUpdate: (callId: string, name: string, status: string, extra?: Record<string, any>) => void
  emitText: (text: string) => void
  requestElicitation: (id: string | number, params: Record<string, any>) => void
}

function createQuestionBridgeHarness(options: {
  acpSessionId?: string
  form?: ScriptedFormConfig | Record<string, any> | "missing"
  permission?: { assert: (input: any) => Promise<void> }
  storage?: any
  bridgeOptions?: Partial<BridgeOptions>
  onPrompt: (proc: BridgeAcpProcess, controls: QuestionHarnessControls, signal?: AbortSignal) => Promise<any>
}) {
  const storage = options.storage ?? createTestStorage()
  const promptCalls: any[] = []
  const promptTexts: string[] = []
  const replies: Array<{ id: string | number; result: any }> = []
  const errors: Array<{ id: string | number; code: number; message: string }> = []
  const cancels: string[] = []
  const createdForms: any[] = []
  const cancelledForms: any[] = []
  const replyWaiters: Array<{ target: number; resolve: () => void }> = []
  const errorWaiters: Array<{ target: number; resolve: () => void }> = []
  let formSeq = 0
  let cancelNotifier: (() => void) | undefined
  let activeProc!: BridgeAcpProcess
  let bridge!: Bridge

  const isScriptedConfig = (v: any): v is ScriptedFormConfig =>
    v && typeof v === "object" && (v.type === "reply" || v.type === "cancel" || v.type === "pending" || v.type === "throw")

  let formService: Record<string, any> | undefined
  if (options.form && options.form !== "missing") {
    if (isScriptedConfig(options.form)) {
      const cfg = options.form
      if (cfg.type === "throw") {
        formService = {
          create: async () => {
            throw new Error(cfg.error ?? "form service down")
          },
        }
      } else {
        formService = {
          create: async (input: any) => {
            const seq = ++formSeq
            const id =
              cfg.type === "pending"
                ? (cfg.id ?? `frm_pending_${seq}`)
                : `${cfg.idPrefix ?? "frm_h"}_${seq}`
            const formInfo = { id, sessionID: input.sessionID, title: input.title, metadata: input.metadata, fields: input.fields }
            createdForms.push(formInfo)

            if (cfg.type === "pending") {
              cfg.onCreate?.(input)
              return formInfo
            }

            const replyAnswer =
              cfg.type === "reply"
                ? typeof cfg.answer === "function"
                  ? cfg.answer(seq, input)
                  : cfg.answer
                : undefined

            // Event-only delivery: settle via form.replied / form.cancelled events.
            // (`form.get` polling recovery lands in a later slice.)
            setTimeout(() => {
              if (cfg.type === "reply") {
                bridge.handleEvent({
                  id: `evt_r_${seq}`,
                  created: Date.now(),
                  type: "form.replied",
                  data: { id, sessionID: input.sessionID, answer: replyAnswer },
                })
              } else {
                // Host mock mirrors the bundled-host shape: `form.cancelled` omits `message`.
                bridge.handleEvent({
                  id: `evt_c_${seq}`,
                  created: Date.now(),
                  type: "form.cancelled",
                  data: { id, sessionID: input.sessionID },
                })
              }
            }, 0)
            return formInfo
          },
          cancel: async (input: any) => {
            cancelledForms.push(input)
          },
        }
      }
    } else {
      formService = options.form
    }
  }

  bridge = new Bridge(
    {
      storage,
      ...(options.permission ? { permission: options.permission } : {}),
      session: {
        get: async () => ({ location: { directory: process.cwd() } }),
        ...(formService ? { form: formService } : {}),
      },
    },
    process.cwd(),
    () => undefined,
    {
      ...(options.bridgeOptions ?? {}),
      createProcess: () =>
        createMockAcpProcess((proc) => ({
          newSession: async () => ({ sessionId: options.acpSessionId ?? "acp_q_harness" }),
          replyResult: (id, result) => {
            replies.push({ id, result })
            for (let i = replyWaiters.length - 1; i >= 0; i--) {
              if (replies.length >= replyWaiters[i]!.target) {
                const [w] = replyWaiters.splice(i, 1)
                w!.resolve()
              }
            }
          },
          replyError: (id, code, message) => {
            errors.push({ id, code, message })
            for (let i = errorWaiters.length - 1; i >= 0; i--) {
              if (errors.length >= errorWaiters[i]!.target) {
                const [w] = errorWaiters.splice(i, 1)
                w!.resolve()
              }
            }
          },
          notify: (method) => {
            if (method === "session/cancel") {
              cancels.push(method)
              cancelNotifier?.()
            }
          },
          prompt: async (_sid, blocks, signal) => {
            promptCalls.push(blocks)
            const firstText = blocks.find((b) => b.type === "text")
            promptTexts.push(firstText && firstText.type === "text" ? firstText.text : "")
            activeProc = proc
            return options.onPrompt(proc, controls, signal)
          },
        })),
    },
  )

  const waitForCount = (
    items: readonly unknown[],
    waiters: Array<{ target: number; resolve: () => void }>,
    target: number,
    label: string,
    timeoutMs = 2_000,
  ): Promise<void> => {
    if (items.length >= target) return Promise.resolve()
    let waiter!: { target: number; resolve: () => void }
    const pending = new Promise<void>((resolve) => {
      waiter = { target, resolve }
      waiters.push(waiter)
    })
    return withTimeout(pending, `${label} (count >= ${target})`, timeoutMs).catch((err) => {
      const idx = waiters.indexOf(waiter)
      if (idx !== -1) waiters.splice(idx, 1)
      throw err
    })
  }

  const makeControls = (): QuestionHarnessControls => {
    const base: any = {
      promptCalls,
      promptTexts,
      replies,
      errors,
      cancels,
      createdForms,
      cancelledForms,
      set resolveCancel(fn: (() => void) | undefined) {
        cancelNotifier = fn
      },
      get resolveCancel() {
        return cancelNotifier
      },
      waitForReplies: (target = 1, timeoutMs = 2_000) =>
        waitForCount(replies, replyWaiters, target, "elicitation reply", timeoutMs),
      waitForErrors: (target = 1, timeoutMs = 2_000) =>
        waitForCount(errors, errorWaiters, target, "elicitation error", timeoutMs),
      emitAskCall: (callId: string, questions: any[], opts?: { pending?: boolean }) => {
        activeProc.onUpdate?.({
          update: {
            sessionUpdate: "tool_call",
            toolCallId: callId,
            name: "ask_question",
            status: "in_progress",
            rawInput: { questions },
          },
        })
        if (opts?.pending) {
          activeProc.onUpdate?.({
            update: {
              sessionUpdate: "tool_call_update",
              toolCallId: callId,
              name: "ask_question",
              status: "pending",
            },
          })
        }
      },
      emitToolUpdate: (callId: string, name: string, status: string, extra?: Record<string, any>) => {
        activeProc.onUpdate?.({
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId: callId,
            name,
            status,
            ...(extra ?? {}),
          },
        })
      },
      emitText: (text: string) => {
        activeProc.onUpdate?.({
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text } },
        })
      },
      requestElicitation: (id: string | number, params: Record<string, any>) => {
        activeProc.onServerRequest?.({
          id,
          method: "elicitation/create",
          params: { mode: "form", ...params },
        })
      },
    }
    return base
  }

  const controls = makeControls()

  return { bridge, storage, controls }
}

describe("Bridge ACP elicitation/create handling", () => {
  const waitForPromptAbort = (signal?: AbortSignal): Promise<never> =>
    new Promise((_resolve, reject) => {
      const fail = () => {
        const err = new Error("ACP request aborted") as any
        err.name = "AbortError"
        reject(err)
      }
      if (signal?.aborted) {
        fail()
        return
      }
      signal?.addEventListener("abort", fail, { once: true })
    })

  it("handles 3-question elicitation/create within a single session/prompt turn without duplication", async () => {
    const permChecks: any[] = []
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_elicit_3q",
      form: {
        type: "reply",
        answer: { q0: "Blue", q1: ["Alpha", "Gamma", "custom write-in"], q2: "(Recommended) Normal" },
      },
      permission: {
        assert: async (input) => {
          permChecks.push(input)
        },
      },
      onPrompt: async (_proc, c) => {
        c.emitAskCall(
          "call_elicit_1",
          [
            { question: "Color?", options: ["Red", "Blue"], is_multi_select: false },
            { question: "Tags?", options: ["Alpha", "Beta", "Gamma"], is_multi_select: true },
            { question: "Priority?", options: ["(Recommended) Normal", "Urgent"], is_multi_select: false },
          ],
          { pending: true },
        )
        c.requestElicitation(101, {
          sessionId: "acp_elicit_3q",
          toolCallId: "call_elicit_1",
          message: "The agent has 3 questions.",
          requestedSchema: {
            type: "object",
            properties: {
              q1: { type: "string", title: "Color?", oneOf: [{ const: "1", title: "Red" }, { const: "2", title: "Blue" }] },
              q1_other: { type: "string", title: "Other" },
              q2: {
                type: "array",
                title: "Tags?",
                items: { anyOf: [{ const: "1", title: "Alpha" }, { const: "2", title: "Beta" }, { const: "3", title: "Gamma" }] },
              },
              q2_other: { type: "string", title: "Other" },
              q3: {
                type: "string",
                title: "Priority?",
                oneOf: [{ const: "1", title: "(Recommended) Normal" }, { const: "2", title: "Urgent" }],
              },
              q3_other: { type: "string", title: "Other" },
            },
          },
        })
        await c.waitForReplies(1)
        c.emitToolUpdate("call_elicit_1", "ask_question", "in_progress")
        c.emitToolUpdate("call_elicit_1", "ask_question", "completed")
        c.emitText("Continuing with your choices.")
        return { stopReason: "end_turn", usage: { inputTokens: 1200, outputTokens: 80 } }
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_elicit_3q", "x-opencode-agent": "plan" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask 3 questions" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.promptCalls.length, 1)
      assert.equal(permChecks.length, 1)
      assert.equal(permChecks[0].action, "question")
      assert.deepEqual(permChecks[0].resources, ["*"])
      assert.equal(controls.createdForms.length, 1)
      assert.deepEqual(controls.replies, [
        {
          id: 101,
          result: { action: "accept", content: { q1: "2", q2: ["1", "3"], q2_other: "custom write-in", q3: "1" } },
        },
      ])

      const toolResults = chunks.filter((c) => c.type === "tool-result")
      assert.equal(toolResults.length, 1)
      assert.equal(toolResults[0].toolName, "question")
      assert.equal(toolResults[0].isError, false)
      assert.equal(
        toolResults[0].result,
        'User has answered your questions: "Color?"="Blue", "Tags?"="Alpha, Gamma, custom write-in", "Priority?"="(Recommended) Normal". You can now continue with the user\'s answers in mind.',
      )
      assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Continuing with your choices.")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("ignores trailing tool_call_updates for already-settled ask_question calls", async () => {
    const { bridge } = createQuestionBridgeHarness({
      acpSessionId: "acp_trailing_settle",
      form: { type: "reply", answer: { q0: "Yes" } },
      onPrompt: async (proc, c) => {
        c.emitAskCall("call_settled_1", [{ question: "Proceed?", options: ["Yes", "No"] }], { pending: true })
        c.requestElicitation(109, {
          sessionId: "acp_trailing_settle",
          toolCallId: "call_settled_1",
          requestedSchema: elicitationSchema("Proceed?", ["Yes", "No"]),
        })
        await c.waitForReplies(1)
        c.emitToolUpdate("call_settled_1", "ask_question", "completed")

        // Trailing non-terminal + duplicate terminal updates for the settled ID
        // must not resurrect it, buffer text, or emit duplicate tool chunks.
        proc.onUpdate?.({
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId: "call_settled_1",
            name: "ask_question",
            status: "pending",
          },
        })
        c.emitText("Trailing prose after settle.")
        c.emitToolUpdate("call_settled_1", "ask_question", "completed", { rawOutput: "duplicate" })
        return { stopReason: "end_turn" }
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_trailing_settle" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(chunks.filter((c) => c.type === "tool-call").length, 1)
      const toolResults = chunks.filter((c) => c.type === "tool-result")
      assert.equal(toolResults.length, 1)
      assert.equal(toolResults[0]?.isError, false)
      assert.equal(
        toolResults[0]?.result,
        'User has answered your questions: "Proceed?"="Yes". You can now continue with the user\'s answers in mind.',
      )
      assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Trailing prose after settle.")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("supports back-to-back elicitation/create requests in one turn and rejects non-form mode", async () => {
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_b2b",
      form: {
        type: "reply",
        answer: (seq) => (seq === 1 ? { q0: "Yes" } : { q0: "Deploy now" }),
      },
      onPrompt: async (_proc, c) => {
        c.requestElicitation(10, { sessionId: "acp_b2b", mode: "url", url: "https://example.com" })

        c.emitAskCall("call_b2b_1", [{ question: "Proceed?", options: ["Yes", "No"] }], { pending: true })
        c.requestElicitation(11, {
          sessionId: "acp_b2b",
          toolCallId: "call_b2b_1",
          requestedSchema: elicitationSchema("Proceed?", ["Yes", "No"]),
        })
        await c.waitForReplies(1)
        c.emitToolUpdate("call_b2b_1", "ask_question", "completed")

        c.emitAskCall("call_b2b_2", [{ question: "Action?", options: ["Deploy now", "Wait"] }], { pending: true })
        c.requestElicitation(12, {
          sessionId: "acp_b2b",
          toolCallId: "call_b2b_2",
          requestedSchema: elicitationSchema("Action?", ["Deploy now", "Wait"]),
        })
        await c.waitForReplies(2)
        c.emitToolUpdate("call_b2b_2", "ask_question", "completed")
        c.emitText("Deployed!")
        return { stopReason: "end_turn" }
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_b2b" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Go" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.promptCalls.length, 1)
      assert.equal(controls.errors.length, 1)
      assert.equal(controls.errors[0]?.id, 10)
      assert.equal(controls.errors[0]?.code, -32601)
      assert.deepEqual(controls.replies, [
        { id: 11, result: { action: "accept", content: { q1: "1" } } },
        { id: 12, result: { action: "accept", content: { q1: "1" } } },
      ])
      const results = chunks.filter((c) => c.type === "tool-result")
      assert.equal(results.length, 2)
      assert.equal(results[0].isError, false)
      assert.equal(results[1].isError, false)
      assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Deployed!")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("stops elicitation turn via session/cancel on form.cancelled and permission denial instead of replying cancel", async () => {
    for (const scenario of ["dismiss_default", "perm_denied"] as const) {
      let resolvePrompt!: (v: any) => void
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: "acp_elicit_cancel",
        form: { type: "cancel" },
        ...(scenario === "perm_denied"
          ? {
              permission: {
                assert: async (input) => {
                  if (input.action === "question") {
                    const err = new Error("Permission denied: question") as any
                    err._tag = "Permission.BlockedError"
                    throw err
                  }
                },
              },
            }
          : {}),
        onPrompt: (_proc, c) => {
          c.resolveCancel = () => {
            queueMicrotask(() => {
              c.emitToolUpdate("call_ec", "ask_question", "failed")
              resolvePrompt({ stopReason: "cancelled" })
            })
          }
          c.emitAskCall("call_ec", [{ question: "Proceed?", options: ["Yes", "No"] }], { pending: true })
          c.requestElicitation(301, {
            sessionId: "acp_elicit_cancel",
            toolCallId: "call_ec",
            requestedSchema: elicitationSchema("Proceed?", ["Yes", "No"]),
          })
          return new Promise((resolve) => {
            resolvePrompt = resolve
          })
        },
      })

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": `ses_ec_${scenario}` },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)

        assert.equal(controls.replies.length, 0)
        assert.deepEqual(controls.cancels, ["session/cancel"])
        const result = chunks.find((c) => c.type === "tool-result")
        assert.equal(result?.toolName, "question")
        assert.equal(result?.isError, true)
        assert.equal(
          result?.result,
          scenario === "perm_denied" ? "Permission denied: question" : DISMISSED_QUESTION_MESSAGE,
        )
        assert.equal(chunks.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  it("takes the session/cancel dismissal path when the ask entry was first seen via tool_call_update or parsed zero questions", async () => {
    for (const variant of [
      "update_first_seen",
      "zero_questions",
      "zero_questions_uppercase",
      "zero_questions_padded",
    ] as const) {
      let resolvePrompt!: (v: any) => void
      const callId = `call_miss_${variant}`
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: `acp_miss_${variant}`,
        form: { type: "cancel" },
        onPrompt: (proc, c) => {
          c.resolveCancel = () => {
            queueMicrotask(() => {
              c.emitToolUpdate(callId, "ask_question", "failed")
              resolvePrompt({ stopReason: "cancelled" })
            })
          }
          if (variant === "update_first_seen") {
            proc.onUpdate?.({
              update: {
                sessionUpdate: "tool_call_update",
                toolCallId: callId,
                name: "ask_question",
                status: "pending",
                rawInput: { questions: [{ question: "Proceed?", options: ["Yes", "No"] }] },
              },
            })
          } else if (variant === "zero_questions_uppercase") {
            // Detection is case-insensitive; entry emits and settles as "question".
            proc.onUpdate?.({
              update: {
                sessionUpdate: "tool_call",
                toolCallId: callId,
                name: "ASK_QUESTION",
                status: "in_progress",
                rawInput: { questions: [] },
              },
            })
          } else if (variant === "zero_questions_padded") {
            // Detection trims; entry emits and settles as "question" even for
            // a padded, zero-question name.
            proc.onUpdate?.({
              update: {
                sessionUpdate: "tool_call",
                toolCallId: callId,
                name: " ASK_QUESTION ",
                status: "in_progress",
                rawInput: { questions: [] },
              },
            })
          } else {
            // tool_call payload parses to zero questions -> still "question".
            c.emitAskCall(callId, [], { pending: true })
          }
          c.requestElicitation(302, {
            sessionId: `acp_miss_${variant}`,
            toolCallId: callId,
            requestedSchema: elicitationSchema("Proceed?", ["Yes", "No"]),
          })
          return new Promise((resolve) => {
            resolvePrompt = resolve
          })
        },
      })

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": `ses_miss_${variant}` },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)

        assert.equal(controls.replies.length, 0)
        assert.deepEqual(controls.cancels, ["session/cancel"])
        const inputStart = chunks.find((c) => c.type === "tool-input-start")
        const toolCall = chunks.find((c) => c.type === "tool-call")
        const result = chunks.find((c) => c.type === "tool-result")
        assert.equal(inputStart?.toolName, "question")
        assert.equal(toolCall?.toolName, "question")
        assert.equal(result?.toolName, "question")
        if (variant !== "update_first_seen") {
          assert.equal(toolCall?.input, JSON.stringify({ questions: [] }))
        }
        assert.equal(result?.isError, true)
        assert.equal(result?.result, DISMISSED_QUESTION_MESSAGE)
        assert.equal(chunks.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  it("attributes dismissal when an unnamed initial tool_call later reveals name: ask_question with zero questions", async () => {
    let resolvePrompt!: (v: any) => void
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_late_isask_zero",
      form: { type: "cancel" },
      onPrompt: (proc, c) => {
        c.resolveCancel = () => {
          queueMicrotask(() => {
            c.emitToolUpdate("call_late_isask", "ask_question", "failed")
            resolvePrompt({ stopReason: "cancelled" })
          })
        }
        proc.onUpdate?.({
          update: {
            sessionUpdate: "tool_call",
            toolCallId: "call_late_isask",
            kind: "other",
            status: "in_progress",
            rawInput: {},
          },
        })
        proc.onUpdate?.({
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId: "call_late_isask",
            name: "ask_question",
            status: "pending",
            rawInput: { questions: [] },
          },
        })
        c.requestElicitation(303, {
          sessionId: "acp_late_isask_zero",
          toolCallId: "call_late_isask",
          requestedSchema: elicitationSchema("Proceed?", ["Yes", "No"]),
        })
        return new Promise((resolve) => {
          resolvePrompt = resolve
        })
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_late_isask_zero" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.replies.length, 0)
      assert.deepEqual(controls.cancels, ["session/cancel"])
      const toolCall = chunks.find((c) => c.type === "tool-call")
      const result = chunks.find((c) => c.type === "tool-result")
      // tool-result matches the originally emitted tool-call toolName.
      assert.equal(toolCall?.toolName, "acp_other")
      assert.equal(result?.toolName, "acp_other")
      assert.equal(result?.isError, true)
      assert.equal(result?.result, DISMISSED_QUESTION_MESSAGE)
    } finally {
      await bridge.disposeAll()
    }
  })

  it("falls back to bullet text instead of presenting a form when the form event stream is disabled", async () => {
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_dead_stream",
      form: { type: "reply", answer: { q0: "Yes" } },
      onPrompt: async (_proc, c) => {
        c.emitAskCall("call_dead", [{ question: "Proceed?", options: ["Yes"] }], { pending: true })
        c.requestElicitation(304, {
          sessionId: "acp_dead_stream",
          toolCallId: "call_dead",
          requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
        })
        await c.waitForErrors(1)
        c.emitText("Proceed?\n- [1] Yes")
        return { stopReason: "end_turn" }
      },
    })
    bridge.onFormEventStreamDisabled()

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_dead_stream" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.createdForms.length, 0)
      assert.equal(controls.errors[0]?.code, -32601)
      assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Proceed?\n- [1] Yes")
      const result = chunks.find((c) => c.type === "tool-result")
      assert.equal(result?.toolName, "question")
      assert.equal(result?.isError, false)
      assert.equal(result?.result, "Waiting for user response.")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("upgrades an empty-payload ask entry when a later pending update carries the questions", async () => {
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_late_payload",
      form: { type: "reply", answer: { q0: "1" } },
      onPrompt: async (proc, c) => {
        // tool_call arrives with an empty payload: emits "question" with empty
        // questions list, then upgrades askQuestions on the pending update.
        c.emitAskCall("call_late", [], { pending: false })
        proc.onUpdate?.({
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId: "call_late",
            name: "ask_question",
            status: "pending",
            rawInput: { questions: [{ question: "Pick?", options: ["1"] }] },
          },
        })
        c.emitText("Pick?\n- [1] 1")
        return { stopReason: "end_turn" }
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_late_payload" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.createdForms.length, 0)
      assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Pick?\n- [1] 1")
      const toolCall = chunks.find((c) => c.type === "tool-call")
      const result = chunks.find((c) => c.type === "tool-result")
      assert.equal(toolCall?.toolName, "question")
      assert.equal(toolCall?.input, JSON.stringify({ questions: [] }))
      assert.equal(result?.isError, false)
      assert.equal(result?.result, "Waiting for user response.")
      assert.equal(result?.toolName, "question")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("upgrades an empty-payload ask entry from a nameless pending update carrying rawInput", async () => {
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_late_nameless",
      form: { type: "reply", answer: { q0: "1" } },
      onPrompt: async (proc, c) => {
        c.emitAskCall("call_late_nameless", [], { pending: false })
        proc.onUpdate?.({
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId: "call_late_nameless",
            status: "pending",
            rawInput: { questions: [{ question: "Pick?", options: ["1"] }] },
          },
        })
        c.requestElicitation(319, {
          sessionId: "acp_late_nameless",
          toolCallId: "call_late_nameless",
          requestedSchema: { type: "object", properties: { q1: { type: "string", enum: ["1"] } } },
        })
        await c.waitForReplies(1)
        c.emitToolUpdate("call_late_nameless", "ask_question", "completed")
        return { stopReason: "end_turn" }
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_late_nameless" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      // Upgraded fallback questions title the untitled schema property.
      assert.equal(controls.createdForms[0]?.fields?.[0]?.title, "Pick?")
      assert.deepEqual(controls.replies, [{ id: 319, result: { action: "accept", content: { q1: "1" } } }])
      const result = chunks.find((c) => c.type === "tool-result")
      assert.equal(result?.toolName, "question")
      assert.equal(result?.isError, false)
    } finally {
      await bridge.disposeAll()
    }
  })

  it("falls back to bullet text instead of cancelling when permission.assert throws an unexpected error", async () => {
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_perm_broken",
      form: { type: "reply", answer: { q0: "Yes" } },
      permission: {
        assert: async () => {
          throw new Error("host exploded")
        },
      },
      onPrompt: async (_proc, c) => {
        c.emitAskCall("call_perm_broken", [{ question: "Proceed?", options: ["Yes"] }], { pending: true })
        c.requestElicitation(309, {
          sessionId: "acp_perm_broken",
          toolCallId: "call_perm_broken",
          requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
        })
        await c.waitForErrors(1)
        c.emitText("Proceed?\n- [1] Yes")
        return { stopReason: "end_turn" }
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_perm_broken" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.deepEqual(controls.cancels, [])
      assert.equal(controls.replies.length, 0)
      assert.equal(controls.errors[0]?.code, -32601)
      assert.equal(controls.createdForms.length, 0)
      assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Proceed?\n- [1] Yes")
      const result = chunks.find((c) => c.type === "tool-result")
      assert.equal(result?.isError, false)
      assert.equal(result?.result, "Waiting for user response.")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("settles a zero-question pending ask entry via the ask fallback paths when no elicitation arrives", async () => {
    for (const stopReason of ["end_turn", "cancelled"] as const) {
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: `acp_zero_fb_${stopReason}`,
        form: { type: "reply", answer: { q0: "1" } },
        onPrompt: async (_proc, c) => {
          // tool_call parses to zero questions; still emits/settles as "question".
          c.emitAskCall("call_zero_fb", [], { pending: true })
          c.emitText("Pick?\n- [1] 1")
          return { stopReason }
        },
      })

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": `ses_zero_fb_${stopReason}` },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        const inputStart = chunks.find((c) => c.type === "tool-input-start")
        const toolCall = chunks.find((c) => c.type === "tool-call")
        const result = chunks.find((c) => c.type === "tool-result")
        const flushed = chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join("")

        assert.equal(controls.createdForms.length, 0)
        assert.equal(inputStart?.toolName, "question")
        assert.equal(toolCall?.toolName, "question")
        assert.equal(toolCall?.input, JSON.stringify({ questions: [] }))
        assert.equal(result?.toolName, "question")
        if (stopReason === "end_turn") {
          assert.equal(flushed, "Pick?\n- [1] 1")
          assert.equal(result?.isError, false)
          assert.equal(result?.result, "Waiting for user response.")
        } else {
          assert.equal(flushed, "")
          assert.equal(result?.isError, true)
          assert.equal(result?.result, DISMISSED_QUESTION_MESSAGE)
        }
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  it("falls back to unavailable when a form event's sessionID does not match the waiter", async () => {
    let bridgeRef!: Bridge
    const cancelled: any[] = []
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_mismatch",
      form: {
        create: async (input: any) => {
          const info = { id: "frm_mismatch", sessionID: input.sessionID, title: input.title, metadata: input.metadata, fields: input.fields }
          setTimeout(() => {
            bridgeRef.handleEvent({
              id: "evt_mismatch",
              created: Date.now(),
              type: "form.replied",
              data: { id: "frm_mismatch", sessionID: "ses_someone_else", answer: { q0: "Yes" } },
            })
          }, 0)
          return info
        },
        cancel: async (input: any) => {
          cancelled.push(input)
        },
      },
      onPrompt: async (_proc, c) => {
        c.emitAskCall("call_mismatch", [{ question: "Proceed?", options: ["Yes"] }], { pending: true })
        c.requestElicitation(313, {
          sessionId: "acp_mismatch",
          toolCallId: "call_mismatch",
          requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
        })
        await c.waitForErrors(1)
        c.emitText("Proceed?\n- [1] Yes")
        return { stopReason: "end_turn" }
      },
    })
    bridgeRef = bridge

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_mismatch" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.errors[0]?.code, -32601)
      assert.equal(controls.replies.length, 0)
      assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Proceed?\n- [1] Yes")
      assert.equal(chunks.find((c) => c.type === "tool-result")?.result, "Waiting for user response.")
      // The mismatched host form is cancelled, not left presented.
      assert.deepEqual(cancelled, [{ sessionID: "ses_mismatch", formID: "frm_mismatch" }])
    } finally {
      await bridge.disposeAll()
    }
  })

  it("logs and best-effort cancels when session.form.create returns no usable form id", async () => {
    for (const variant of ["numeric_id", "no_id", "object_id"] as const) {
      const warnings: any[] = []
      const origWarn = console.warn
      console.warn = (...args: any[]) => {
        warnings.push(args)
      }
      const cancelled: any[] = []
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: `acp_noid_${variant}`,
        form: {
          create: async (input: any) =>
            variant === "numeric_id"
              ? { id: 12345, sessionID: input.sessionID, title: input.title, metadata: input.metadata, fields: input.fields }
              : variant === "object_id"
                ? { id: { weird: true }, sessionID: input.sessionID, title: input.title, metadata: input.metadata, fields: input.fields }
                : { sessionID: input.sessionID, title: input.title, metadata: input.metadata, fields: input.fields },
          cancel: async (input: any) => {
            cancelled.push(input)
          },
        },
        onPrompt: async (_proc, c) => {
          c.emitAskCall(`call_noid_${variant}`, [{ question: "Proceed?", options: ["Yes"] }], { pending: true })
          c.requestElicitation(314, {
            sessionId: `acp_noid_${variant}`,
            toolCallId: `call_noid_${variant}`,
            requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
          })
          await c.waitForErrors(1)
          c.emitText("Proceed?\n- [1] Yes")
          return { stopReason: "end_turn" }
        },
      })

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": `ses_noid_${variant}` },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)

        assert.equal(controls.errors[0]?.code, -32601)
        assert.equal(controls.replies.length, 0)
        assert.equal(
          warnings.some((w) => String(w[0] ?? "").includes("session.form.create returned no usable form id")),
          true,
        )
        assert.deepEqual(
          cancelled,
          variant === "numeric_id" ? [{ sessionID: `ses_noid_${variant}`, formID: "12345" }] : [],
        )
        assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Proceed?\n- [1] Yes")
        assert.equal(chunks.find((c) => c.type === "tool-result")?.result, "Waiting for user response.")
      } finally {
        console.warn = origWarn
        await bridge.disposeAll()
      }
    }
  })

  it("adopts an ask entry registered during the form wait when dismissal resolves", async () => {
    let procRef!: any
    let bridgeRef!: Bridge
    let resolvePrompt!: (v: any) => void
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_late_register",
      form: {
        create: async (input: any) => {
          const info = { id: "frm_late_register", sessionID: input.sessionID, title: input.title, metadata: input.metadata, fields: input.fields }
          // The ask tool_call registers only now, while create is in flight.
          procRef.onUpdate?.({
            update: {
              sessionUpdate: "tool_call",
              toolCallId: "call_late_register",
              name: "ask_question",
              status: "in_progress",
              rawInput: { questions: [{ question: "Proceed?", options: ["Yes", "No"] }] },
            },
          })
          setTimeout(() => {
            bridgeRef.handleEvent({
              id: "evt_late_register",
              created: Date.now(),
              type: "form.cancelled",
              data: { id: "frm_late_register", sessionID: input.sessionID },
            })
          }, 0)
          return info
        },
      },
      onPrompt: (proc, c) => {
        procRef = proc
        c.resolveCancel = () => {
          queueMicrotask(() => {
            c.emitToolUpdate("call_late_register", "ask_question", "failed")
            resolvePrompt({ stopReason: "cancelled" })
          })
        }
        // Elicitation arrives before any tool_call for it has registered.
        c.requestElicitation(315, {
          sessionId: "acp_late_register",
          toolCallId: "call_late_register",
          requestedSchema: elicitationSchema("Proceed?", ["Yes", "No"]),
        })
        return new Promise((resolve) => {
          resolvePrompt = resolve
        })
      },
    })
    bridgeRef = bridge

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_late_register" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.replies.length, 0)
      assert.deepEqual(controls.cancels, ["session/cancel"])
      const result = chunks.find((c) => c.type === "tool-result")
      assert.equal(result?.toolName, "question")
      assert.equal(result?.isError, true)
      assert.equal(result?.result, DISMISSED_QUESTION_MESSAGE)
    } finally {
      await bridge.disposeAll()
    }
  })

  it("settles an open ask entry that ends the turn without a pending update or elicitation as Waiting fallback", async () => {
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_no_pending",
      form: { type: "reply", answer: { q0: "1" } },
      onPrompt: async (_proc, c) => {
        // tool_call only: no status:pending update, no elicitation.
        c.emitAskCall("call_no_pending", [{ question: "Pick?", options: ["1"] }], { pending: false })
        c.emitText("Pick?\n- [1] 1")
        return { stopReason: "end_turn" }
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_no_pending" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.createdForms.length, 0)
      assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Pick?\n- [1] 1")
      const result = chunks.find((c) => c.type === "tool-result")
      assert.equal(result?.toolName, "question")
      assert.equal(result?.isError, false)
      assert.equal(result?.result, "Waiting for user response.")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("persists initial sync on a delivered elicitation even when it is rejected as unsupported mode", async () => {
    const storage = createTestStorage()
    let recordDuringPrompt: any
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_persist_early",
      storage,
      form: { type: "reply", answer: { q0: "Yes" } },
      onPrompt: async (_proc, c) => {
        c.requestElicitation(316, { sessionId: "acp_persist_early", mode: "url", url: "https://example.com" })
        await c.waitForErrors(1)
        // Prompt has not returned yet: the seeded record must already exist,
        // because a supersede here would otherwise re-seed history next turn.
        recordDuringPrompt = await storage.get("antigravity-acp:session:ses_persist_early")
        return { stopReason: "end_turn" }
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_persist_early" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      await readAllChunks(res.stream)

      assert.equal(controls.errors[0]?.code, -32601)
      assert.equal(recordDuringPrompt?.sessionId, "acp_persist_early")
      assert.equal("seeded" in (recordDuringPrompt ?? {}), false)
    } finally {
      await bridge.disposeAll()
    }
  })

  it("persists initial sync when an elicitation arrives after the turn already aborted", async () => {
    const ac = new AbortController()
    const storage = createTestStorage()
    const started = createDeferred()
    let procRef!: any
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_persist_aborted",
      storage,
      form: { type: "reply", answer: { q0: "Yes" } },
      onPrompt: (_proc, _c, signal) => {
        procRef = _proc
        started.resolve()
        return new Promise((_resolve, reject) => {
          signal?.addEventListener("abort", () => {
            const err = new Error("ACP request aborted") as any
            err.name = "AbortError"
            reject(err)
          })
        })
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_persist_aborted" },
        abortSignal: ac.signal,
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      await withTimeout(started.promise, "prompt started")
      ac.abort()
      await readAllChunks(res.stream)

      // Elicitation delivered into the already-aborted turn: still no JSON-RPC
      // reply, but the seeded record must be persisted (agy committed the
      // prompt blocks before the abort landed).
      procRef.onServerRequest?.({
        id: 317,
        method: "elicitation/create",
        params: {
          mode: "form",
          sessionId: "acp_persist_aborted",
          toolCallId: "call_aborted",
          requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
        },
      })
      await new Promise((r) => setTimeout(r, 20))

      assert.equal(controls.replies.length, 0)
      assert.equal(controls.errors.length, 0)
      const record = await storage.get("antigravity-acp:session:ses_persist_aborted")
      assert.equal(record?.sessionId, "acp_persist_aborted")
      assert.equal("seeded" in (record ?? {}), false)
    } finally {
      await bridge.disposeAll()
    }
  })

  it("serializes late post-abort persistInitialSync writes ahead of subsequent turn storeSession", async () => {
    const baseStorage = createTestStorage()
    const writeLog: string[] = []
    const u1WriteStarted = createDeferred()
    const turn1Started = createDeferred()
    const turn2PromptFinished = createDeferred()
    let allowU1Write!: () => void
    const allowU1WritePromise = new Promise<void>((resolve) => {
      allowU1Write = resolve
    })

    const delayedStorage = {
      get: (k: string) => baseStorage.get(k),
      remove: (k: string) => baseStorage.remove(k),
      set: async (k: string, v: any) => {
        if (k === "antigravity-acp:session:ses_sync_serial") {
          if (v?.lastSyncedUserId === "u1") {
            u1WriteStarted.resolve()
            await allowU1WritePromise
            await baseStorage.set(k, v)
            writeLog.push("u1")
            return
          }
          if (v?.lastSyncedUserId === "u2") {
            await baseStorage.set(k, v)
            writeLog.push("u2")
            return
          }
        }
        await baseStorage.set(k, v)
      },
    }

    const ac1 = new AbortController()
    let procRef!: any
    const { bridge } = createQuestionBridgeHarness({
      acpSessionId: "acp_sync_serial",
      storage: delayedStorage,
      bridgeOptions: { cancelDrainTimeoutMs: 25 },
      onPrompt: (proc, c, signal) => {
        if (c.promptCalls.length === 1) {
          procRef = proc
          turn1Started.resolve()
          return waitForPromptAbort(signal)
        }
        turn2PromptFinished.resolve()
        return Promise.resolve({ stopReason: "end_turn" })
      },
    })

    try {
      const res1 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_sync_serial" },
        abortSignal: ac1.signal,
        prompt: [msg("user", "First", "u1")],
      })
      await withTimeout(turn1Started.promise, "turn 1 started")
      ac1.abort()
      await readAllChunks(res1.stream)

      procRef.onServerRequest?.({
        id: 318,
        method: "elicitation/create",
        params: {
          mode: "form",
          sessionId: "acp_sync_serial",
          toolCallId: "call_serial_1",
          requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
        },
      })
      await withTimeout(u1WriteStarted.promise, "late u1 storage write started")

      const keepAlive = setInterval(() => {}, 15)
      try {
        const res2 = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_sync_serial" },
          prompt: [msg("user", "Second", "u2")],
        })
        const read2 = readAllChunks(res2.stream)
        await withTimeout(turn2PromptFinished.promise, "turn 2 prompt finished")
        for (let i = 0; i < 10; i++) await new Promise<void>((r) => setImmediate(r))
        assert.deepEqual(writeLog, [])

        allowU1Write()
        await read2
        assert.deepEqual(writeLog, ["u1", "u2"])
        assert.equal((await baseStorage.get("antigravity-acp:session:ses_sync_serial"))?.lastSyncedUserId, "u2")
      } finally {
        clearInterval(keepAlive)
      }
    } finally {
      allowU1Write?.()
      await bridge.disposeAll()
    }
  })

  it("ignores stale elicitation/create from a recycled process without regressing lastSyncedUserId", async () => {
    const baseStorage = createTestStorage()
    const syncedWrites: string[] = []
    const trackingStorage = {
      get: (k: string) => baseStorage.get(k),
      remove: (k: string) => baseStorage.remove(k),
      set: async (k: string, v: any) => {
        if (k === "antigravity-acp:session:ses_recycle_sync" && v?.lastSyncedUserId) {
          syncedWrites.push(String(v.lastSyncedUserId))
        }
        await baseStorage.set(k, v)
      },
    }

    let procIndex = 0
    let proc1!: BridgeAcpProcess
    let proc1Disposed = false
    let savedProc1ServerRequest: ((msg: any) => void) | undefined
    const turn1Started = createDeferred()
    const turn3PromptTexts: string[] = []

    const bridge = new Bridge(
      {
        storage: trackingStorage,
        session: {
          get: async () => ({ location: { directory: process.cwd() } }),
        },
      },
      process.cwd(),
      () => undefined,
      {
        cancelDrainTimeoutMs: 25,
        createProcess: () => {
          const myIndex = ++procIndex
          return createMockAcpProcess((proc) => ({
            newSession: async () => ({ sessionId: "acp_recycle_sync" }),
            resumeSession: async (id) => ({ sessionId: id }),
            waitForIdle: async () => myIndex !== 1,
            dispose: async () => {
              if (myIndex === 1) proc1Disposed = true
            },
            prompt: async (_sid, blocks, signal) => {
              if (myIndex === 1) {
                proc1 = proc
                savedProc1ServerRequest = proc.onServerRequest
                turn1Started.resolve()
                return waitForPromptAbort(signal)
              }
              if (blocks.some((b) => b.type === "text" && b.text.includes("Third"))) {
                const textBlock = blocks.find((b) => b.type === "text")
                turn3PromptTexts.push(textBlock && textBlock.type === "text" ? textBlock.text : "")
              }
              return { stopReason: "end_turn" }
            },
          }))
        },
      },
    )

    try {
      const res1 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_recycle_sync" },
        prompt: [msg("user", "First", "u1")],
      })
      await withTimeout(turn1Started.promise, "turn 1 started")

      const res2 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_recycle_sync" },
        prompt: [msg("user", "Second", "u2")],
      })
      await Promise.all([readAllChunks(res1.stream), readAllChunks(res2.stream)])

      assert.equal(proc1Disposed, true)
      assert.equal(proc1.onUpdate, undefined)
      assert.equal(proc1.onServerRequest, undefined)
      assert.equal(proc1.onAbortRequest, undefined)
      assert.deepEqual(syncedWrites, ["u2"])
      assert.equal((await baseStorage.get("antigravity-acp:session:ses_recycle_sync"))?.lastSyncedUserId, "u2")

      // Simulate a stale server request captured before callback detachment
      // firing after Turn 2 recycled proc1 and advanced lastSyncedUserId to u2.
      savedProc1ServerRequest?.({
        id: 901,
        method: "elicitation/create",
        params: {
          mode: "form",
          sessionId: "acp_recycle_sync",
          toolCallId: "call_stale_1",
          requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
        },
      })
      await new Promise((r) => setTimeout(r, 20))

      assert.deepEqual(syncedWrites, ["u2"])
      assert.equal((await baseStorage.get("antigravity-acp:session:ses_recycle_sync"))?.lastSyncedUserId, "u2")

      const res3 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_recycle_sync" },
        prompt: [
          msg("user", "First", "u1"),
          msg("assistant", "ok1"),
          msg("user", "Second", "u2"),
          msg("assistant", "ok2"),
          msg("user", "Third", "u3"),
        ],
      })
      await readAllChunks(res3.stream)

      assert.equal(turn3PromptTexts.length, 1)
      assert.equal(turn3PromptTexts[0]?.includes("<intervening_conversation>"), false)
      assert.deepEqual(syncedWrites, ["u2", "u3"])
    } finally {
      await bridge.disposeAll()
    }
  })

  it("cancels open elicitation form cleanly when superseded by a new user turn and preserves history sync", async () => {
    const formCreated = createDeferred()
    const storage = createTestStorage()
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_elicit_super",
      storage,
      form: { type: "pending", id: "frm_elicit_super", onCreate: () => formCreated.resolve() },
      onPrompt: (_proc, c, signal) => {
        if (c.promptCalls.length === 1) {
          c.emitAskCall("call_e_super", [{ question: "Choose?", options: ["A", "B"] }], { pending: true })
          c.requestElicitation(401, {
            sessionId: "acp_elicit_super",
            toolCallId: "call_e_super",
            requestedSchema: elicitationSchema("Choose?", ["A", "B"]),
          })
          return new Promise((_resolve, reject) => {
            signal?.addEventListener("abort", () => {
              const err = new Error("ACP request aborted") as any
              err.name = "AbortError"
              reject(err)
            })
          })
        }
        c.emitText("Saw follow-up!")
        return Promise.resolve({ stopReason: "end_turn" })
      },
    })

    try {
      const m1 = [msg("user", "Prior", "u0"), msg("assistant", "Prior reply", "a0"), msg("user", "Start interview", "u1")]
      bridge.recordPendingContext("ses_elicit_super", m1, [])
      const t1 = await bridge.doStream("gemini-4-carbon", { headers: { "x-opencode-session-id": "ses_elicit_super" }, prompt: m1 })
      await withTimeout(formCreated.promise, "elicitation form.create")

      const m2 = [...m1, msg("assistant", "Question asked", "a1"), msg("user", "Here is a screenshot instead", "u2")]
      bridge.recordPendingContext("ses_elicit_super", m2, [])
      const t2 = await bridge.doStream("gemini-4-carbon", { headers: { "x-opencode-session-id": "ses_elicit_super" }, prompt: m2 })

      const [c1, c2] = await Promise.all([readAllChunks(t1.stream), readAllChunks(t2.stream)])

      assert.equal(controls.replies.length, 0)
      assert.deepEqual(controls.cancelledForms, [{ sessionID: "ses_elicit_super", formID: "frm_elicit_super" }])
      assert.equal(controls.cancels.length >= 1, true)
      assert.equal(c1.find((c) => c.type === "tool-result")?.result, DISMISSED_QUESTION_MESSAGE)
      assert.equal(c1.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")

      assert.equal(controls.promptTexts.length, 2)
      assertWrappedPrompt(controls.promptTexts[0]!, "prior_conversation", "Start interview")
      assert.equal(controls.promptTexts[1], "Here is a screenshot instead")
      assert.equal(c2.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Saw follow-up!")
      assert.equal((await storage.get("antigravity-acp:session:ses_elicit_super"))?.lastSyncedUserId, "u2")
      assert.equal("seeded" in ((await storage.get("antigravity-acp:session:ses_elicit_super")) ?? {}), false)
    } finally {
      await bridge.disposeAll()
    }
  })

  it("replies -32601 to elicitation/create and settles buffered bullet text when session.form is unavailable", async () => {
    for (const mode of ["missing", "throws"] as const) {
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: `acp_efb_${mode}`,
        form: mode === "throws" ? { type: "throw" } : "missing",
        onPrompt: async (_proc, c) => {
          c.emitAskCall("call_efb", [{ question: "Pick?", options: ["1", "2"] }], { pending: true })
          c.requestElicitation(501, {
            sessionId: `acp_efb_${mode}`,
            toolCallId: "call_efb",
            requestedSchema: elicitationSchema("Pick?", ["1", "2"]),
          })
          await c.waitForErrors(1)
          c.emitText("\nPick?\n- [1] 1\n- [2] 2\n")
          return { stopReason: "end_turn" }
        },
      })

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": `ses_efb_${mode}` },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)

        assert.equal(controls.errors.length, 1)
        assert.equal(controls.errors[0]?.id, 501)
        assert.equal(controls.errors[0]?.code, -32601)
        assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "\nPick?\n- [1] 1\n- [2] 2\n")
        const result = chunks.find((c) => c.type === "tool-result")
        assert.equal(result?.toolName, "question")
        assert.equal(result?.isError, false)
        assert.equal(result?.result, "Waiting for user response.")
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  it("flushes fallback text even when terminal tool_call_update arrives before session/prompt returns", async () => {
    const caseA = createQuestionBridgeHarness({
      acpSessionId: "acp_flush_a",
      form: "missing",
      onPrompt: async (_proc, c) => {
        c.emitAskCall("call_flush_a", [{ question: "Pick?", options: ["A", "B"] }], { pending: true })
        c.requestElicitation(601, {
          toolCallId: "call_flush_a",
          requestedSchema: elicitationSchema("Pick?", ["A"]),
        })
        await c.waitForErrors(1)
        c.emitText("Pick?\n- [1] A")
        c.emitToolUpdate("call_flush_a", "ask_question", "completed", { rawOutput: "Waiting" })
        return { stopReason: "end_turn" }
      },
    })

    const caseB = createQuestionBridgeHarness({
      acpSessionId: "acp_flush_b",
      form: "missing",
      onPrompt: async (_proc, c) => {
        c.emitAskCall("call_flush_b", [{ question: "Next?", options: ["X"] }], { pending: true })
        c.emitText("Next?\n- [1] X")
        c.emitToolUpdate("call_flush_b", "ask_question", "completed", { rawOutput: "Done" })
        return { stopReason: "end_turn" }
      },
    })

    try {
      const resA = await caseA.bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_flush_a" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunksA = await readAllChunks(resA.stream)
      assert.equal(chunksA.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Pick?\n- [1] A")
      assert.equal(chunksA.filter((c) => c.type === "tool-result").length, 1)
      // Buffered fallback text must land BEFORE the tool-result chunk even when
      // the terminal update beats session/prompt returning (same order as
      // finalizeTurn and settleQuestionAsTextFallback).
      const textIdxA = chunksA.findIndex((c) => c.type === "text-delta")
      const resultIdxA = chunksA.findIndex((c) => c.type === "tool-result")
      assert.equal(textIdxA !== -1 && resultIdxA !== -1 && textIdxA < resultIdxA, true)
      // tool-result must not land inside the still-open bullet text block.
      const textEndIdxA = chunksA.findIndex((c) => c.type === "text-end")
      assert.equal(textEndIdxA !== -1 && textEndIdxA < resultIdxA, true)

      const resB = await caseB.bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_flush_b" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunksB = await readAllChunks(resB.stream)
      assert.equal(chunksB.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Next?\n- [1] X")
      assert.equal(chunksB.filter((c) => c.type === "tool-result").length, 1)
      const textIdxB = chunksB.findIndex((c) => c.type === "text-delta")
      const resultIdxB = chunksB.findIndex((c) => c.type === "tool-result")
      assert.equal(textIdxB !== -1 && resultIdxB !== -1 && textIdxB < resultIdxB, true)
      const textEndIdxB = chunksB.findIndex((c) => c.type === "text-end")
      assert.equal(textEndIdxB !== -1 && textEndIdxB < resultIdxB, true)
    } finally {
      await Promise.all([caseA.bridge.disposeAll(), caseB.bridge.disposeAll()])
    }
  })

  it("keeps non-ask_question tool results intact across accepted, unavailable, denied, and cancelled elicitations", async () => {
    for (const scenario of ["accept", "unavailable", "cancelled", "denied"] as const) {
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: `acp_non_ask_${scenario}`,
        form:
          scenario === "unavailable"
            ? "missing"
            : scenario === "cancelled"
              ? { type: "cancel" }
              : { type: "reply", answer: { q0: "secret-val" } },
        ...(scenario === "denied"
          ? {
              permission: {
                assert: async () => {
                  const err = new Error("Permission denied: question") as any
                  err._tag = "Permission.BlockedError"
                  throw err
                },
              },
            }
          : {}),
        onPrompt: async (proc, c) => {
          proc.onUpdate?.({
            update: {
              sessionUpdate: "tool_call",
              toolCallId: "call_helper",
              name: "mcp_helper",
              status: "in_progress",
              rawInput: { step: "auth" },
            },
          })
          c.requestElicitation(701, {
            toolCallId: "call_helper",
            message: "Token please",
            requestedSchema: { type: "object", properties: { token: { type: "string", title: "Token" } } },
          })
          await (scenario === "unavailable" ? c.waitForErrors(1) : c.waitForReplies(1))
          c.emitToolUpdate("call_helper", "mcp_helper", "completed", {
            content: [{ type: "text", text: `helper:${scenario}` }],
          })
          return { stopReason: "end_turn" }
        },
      })

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": `ses_non_ask_${scenario}` },
          prompt: [{ role: "user", content: [{ type: "text", text: "Run helper" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        assert.deepEqual(controls.cancels, [])
        if (scenario === "unavailable") {
          assert.equal(controls.errors[0]?.code, -32601)
        } else if (scenario === "accept") {
          assert.deepEqual(controls.replies, [{ id: 701, result: { action: "accept", content: { token: "secret-val" } } }])
          // Generic elicitations surface params.message as the form title.
          assert.equal(controls.createdForms[0]?.title, "Token please")
        } else if (scenario === "cancelled") {
          assert.deepEqual(controls.replies, [{ id: 701, result: { action: "cancel" } }])
        } else {
          assert.deepEqual(controls.replies, [{ id: 701, result: { action: "decline" } }])
        }
        const toolResult = chunks.find((c) => c.type === "tool-result")
        assert.equal(toolResult?.toolName, "acp_mcp_helper")
        assert.equal(toolResult?.isError, false)
        assert.equal(toolResult?.result, `helper:${scenario}`)
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  it("falls back cleanly without calling permission.assert when sessionID is __default__", async () => {
    for (const flow of ["elicitation", "pending"] as const) {
      const assertCalls: any[] = []
      const consoleErrors: any[] = []
      const origError = console.error
      console.error = (...args: any[]) => {
        consoleErrors.push(args)
      }

      const { bridge } = createQuestionBridgeHarness({
        acpSessionId: `acp_default_${flow}`,
        form: { type: "pending", id: "should_not_run" },
        permission: {
          assert: async (input) => {
            assertCalls.push(input)
            throw new Error("unexpected __default__ permission check")
          },
        },
        onPrompt: async (_proc, c) => {
          c.emitAskCall(`call_def_${flow}`, [{ question: "Choose?", options: ["A", "B"] }], { pending: true })
          if (flow === "elicitation") {
            c.requestElicitation(801, {
              toolCallId: `call_def_${flow}`,
              requestedSchema: elicitationSchema("Choose?", ["A"]),
            })
            await c.waitForErrors(1)
          }
          c.emitText("Choose?\n- [1] A")
          return { stopReason: "end_turn" }
        },
      })

      try {
        // Deliberately omit x-opencode-session-id so bridge sees "__default__"
        const res = await bridge.doStream("gemini-4-carbon", {
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)

        assert.deepEqual(assertCalls, [])
        assert.deepEqual(consoleErrors, [])
        assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Choose?\n- [1] A")
        const toolResult = chunks.find((c) => c.type === "tool-result")
        assert.equal(toolResult?.toolName, "question")
        assert.equal(toolResult?.isError, false)
        assert.equal(toolResult?.result, "Waiting for user response.")
      } finally {
        console.error = origError
        await bridge.disposeAll()
      }
    }
  })

  it("classifies unclosed ask_question on quota/error as unknown and preserves answered summary on late cancel", async () => {
    // 1. Quota abort while ask_question is open -> unknown final status, not dismissed
    {
      const { bridge } = createQuestionBridgeHarness({
        acpSessionId: "acp_q_quota",
        onPrompt: async (_proc, c) => {
          c.emitAskCall("call_q_quota", [{ question: "Continue?", options: ["Yes"] }])
          c.emitText("RESOURCE_" + "EXHAUSTED: try later")
          return { stopReason: "end_turn" }
        },
      })
      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_q_quota" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        const result = chunks.find((c) => c.type === "tool-result")
        assert.equal(result?.isError, true)
        assert.deepEqual(result?.result, { status: "unknown", message: "ACP did not report a final tool status." })
      } finally {
        await bridge.disposeAll()
      }
    }

    // 2. Transport error while ask_question is open -> unknown final status, not dismissed
    {
      const { bridge } = createQuestionBridgeHarness({
        acpSessionId: "acp_q_err",
        onPrompt: async (_proc, c) => {
          c.emitAskCall("call_q_err", [{ question: "Continue?", options: ["Yes"] }])
          throw new Error("transport exploded")
        },
      })
      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_q_err" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        const result = chunks.find((c) => c.type === "tool-result")
        assert.equal(result?.isError, true)
        assert.deepEqual(result?.result, { status: "unknown", message: "ACP did not report a final tool status." })
      } finally {
        await bridge.disposeAll()
      }
    }

    // 3. Answered question whose turn is cancelled before tool_call_update(completed) preserves answer summary
    {
      const { bridge } = createQuestionBridgeHarness({
        acpSessionId: "acp_late_cancel",
        form: { type: "reply", answer: { q0: "Yes" } },
        onPrompt: async (_proc, c) => {
          c.emitAskCall("call_late_cancel", [{ question: "Confirm?", options: ["Yes", "No"] }], { pending: true })
          c.requestElicitation(901, {
            toolCallId: "call_late_cancel",
            requestedSchema: elicitationSchema("Confirm?", ["Yes"]),
          })
          await c.waitForReplies(1)
          return { stopReason: "cancelled" }
        },
      })
      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_late_cancel" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        const result = chunks.find((c) => c.type === "tool-result")
        assert.equal(result?.isError, false)
        assert.equal(
          result?.result,
          'User has answered your questions: "Confirm?"="Yes". You can now continue with the user\'s answers in mind.',
        )
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  it("settles open ask_question as unknown error when session/prompt resolves with non-end_turn stopReason", async () => {
    for (const stopReason of ["error", "refusal", "max_tokens"] as const) {
      const { bridge } = createQuestionBridgeHarness({
        acpSessionId: `acp_stop_${stopReason}`,
        onPrompt: async (_proc, c) => {
          c.emitAskCall(`call_stop_${stopReason}`, [{ question: "Continue?", options: ["Yes"] }], { pending: true })
          c.emitText("Continue?\n- [1] Yes")
          return { stopReason }
        },
      })
      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": `ses_stop_${stopReason}` },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Continue?\n- [1] Yes")
        const result = chunks.find((c) => c.type === "tool-result")
        assert.equal(result?.toolName, "question")
        assert.equal(result?.isError, true)
        assert.deepEqual(result?.result, { status: "unknown", message: "ACP did not report a final tool status." })
      } finally {
        await bridge.disposeAll()
      }
    }

    // Also when elicitationState === "unavailable" (-32601) and prompt resolves with stopReason: "error".
    {
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: "acp_stop_unavail_err",
        form: "missing",
        onPrompt: async (_proc, c) => {
          c.emitAskCall("call_stop_unavail", [{ question: "Continue?", options: ["Yes"] }], { pending: true })
          c.requestElicitation(941, {
            sessionId: "acp_stop_unavail_err",
            toolCallId: "call_stop_unavail",
            requestedSchema: elicitationSchema("Continue?", ["Yes"]),
          })
          await c.waitForErrors(1)
          c.emitText("Continue?\n- [1] Yes")
          return { stopReason: "error" }
        },
      })
      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_stop_unavail_err" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        assert.equal(controls.errors[0]?.code, -32601)
        assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Continue?\n- [1] Yes")
        const textEndIdx = chunks.findIndex((c) => c.type === "text-end")
        const resultIdx = chunks.findIndex((c) => c.type === "tool-result")
        assert.equal(textEndIdx !== -1 && textEndIdx < resultIdx, true)
        const result = chunks[resultIdx]
        assert.equal(result?.toolName, "question")
        assert.equal(result?.isError, true)
        assert.deepEqual(result?.result, { status: "unknown", message: "ACP did not report a final tool status." })
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  it("suppresses buffered fallback text on terminal tool_call_update with status cancelled", async () => {
    const { bridge } = createQuestionBridgeHarness({
      acpSessionId: "acp_cancel_upd_flush",
      onPrompt: async (_proc, c) => {
        c.emitAskCall("call_cancel_upd", [{ question: "Choose?", options: ["A"] }], { pending: true })
        c.emitText("Choose?\n- [1] A")
        c.emitToolUpdate("call_cancel_upd", "ask_question", "cancelled")
        return { stopReason: "cancelled" }
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_cancel_upd_flush" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)
      assert.deepEqual(
        chunks.filter((c) => c.type === "text-delta"),
        [],
      )
      const result = chunks.find((c) => c.type === "tool-result")
      assert.equal(result?.toolName, "question")
      assert.equal(result?.isError, true)
    } finally {
      await bridge.disposeAll()
    }
  })

  it("aborts dismissed elicitation turn cleanly when agy ignores session/cancel beyond timeout", async () => {
    const warnings: any[] = []
    const origWarn = console.warn
    console.warn = (...args: any[]) => {
      warnings.push(args)
    }

    const { bridge } = createQuestionBridgeHarness({
      acpSessionId: "acp_hang_elicit",
      form: { type: "cancel" },
      bridgeOptions: { elicitationCancelTimeoutMs: 35 },
      onPrompt: (_proc, c, signal) => {
        c.emitAskCall("call_hang", [{ question: "Hang?", options: ["A"] }])
        c.requestElicitation(951, {
          toolCallId: "call_hang",
          requestedSchema: elicitationSchema("Hang?", ["A"]),
        })
        // Intentionally ignore session/cancel; reject only when elicitationCancelTimeoutMs fires abortSignal.
        return new Promise((_resolve, reject) => {
          signal?.addEventListener("abort", () => {
            const err = new Error("ACP request aborted") as any
            err.name = "AbortError"
            reject(err)
          })
        })
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_hang_elicit" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(warnings.length, 1)
      const result = chunks.find((c) => c.type === "tool-result")
      assert.equal(result?.isError, true)
      assert.equal(result?.result, DISMISSED_QUESTION_MESSAGE)
      assert.equal(chunks.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
    } finally {
      console.warn = origWarn
      await bridge.disposeAll()
    }
  })

  it("awaits in-flight persistInitialSync storage write when prompt finishes concurrently", async () => {
    const baseStorage = createTestStorage()
    const writeStarted = createDeferred()
    const formCreated = createDeferred()
    let writeCompleted = false
    let resolveWrite!: () => void
    const allowWrite = new Promise<void>((resolve) => {
      resolveWrite = resolve
    })

    const delayedStorage = {
      get: (k: string) => baseStorage.get(k),
      remove: (k: string) => baseStorage.remove(k),
      set: async (k: string, v: any) => {
        if (k === "antigravity-acp:session:ses_sync_race" && v?.lastSyncedUserId === "u_race") {
          writeStarted.resolve()
          await allowWrite
          writeCompleted = true
        }
        await baseStorage.set(k, v)
      },
    }

    let resolvePrompt!: (v: any) => void
    const { bridge } = createQuestionBridgeHarness({
      acpSessionId: "acp_sync_race",
      storage: delayedStorage,
      form: { type: "pending", id: "frm_race", onCreate: () => formCreated.resolve() },
      onPrompt: (_proc, c) => {
        c.emitAskCall("call_race", [{ question: "Race?", options: ["Go"] }])
        c.requestElicitation(961, {
          toolCallId: "call_race",
          requestedSchema: elicitationSchema("Race?", ["Go"]),
        })
        return new Promise((resolve) => {
          resolvePrompt = resolve
        })
      },
    })

    try {
      const m = [msg("user", "Start", "u0"), msg("assistant", "Ok", "a0"), msg("user", "Run", "u_race")]
      bridge.recordPendingContext("ses_sync_race", m, [])
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_sync_race" },
        prompt: m,
      })

      await withTimeout(writeStarted.promise, "storage write start")
      // Form creation must not block on slow storage persistence.
      await withTimeout(formCreated.promise, "non-blocking form.create")
      assert.equal(writeCompleted, false)

      resolvePrompt({ stopReason: "end_turn" })
      // Deterministic flush instead of a timed wait: the write is gated on
      // allowWrite, so no amount of event-loop progress can complete it (or
      // finish the stream) until resolveWrite() below.
      const flushEventLoop = async () => {
        for (let i = 0; i < 10; i++) await new Promise<void>((r) => setImmediate(r))
      }
      await flushEventLoop()
      assert.equal(writeCompleted, false)

      let streamFinished = false
      const readPromise = readAllChunks(res.stream).then((chunks) => {
        streamFinished = true
        return chunks
      })
      await flushEventLoop()
      assert.equal(streamFinished, false)

      resolveWrite()
      await readPromise
      assert.equal(writeCompleted, true)
      assert.equal((await baseStorage.get("antigravity-acp:session:ses_sync_race"))?.lastSyncedUserId, "u_race")
    } finally {
      resolveWrite?.()
      await bridge.disposeAll()
    }
  })

  it("presents elicitation form and completes turn cleanly even when storage.set rejects", async () => {
    const warnings: any[] = []
    const origWarn = console.warn
    console.warn = (...args: any[]) => {
      warnings.push(args)
    }

    const baseStorage = createTestStorage()
    const failingStorage = {
      get: (k: string) => baseStorage.get(k),
      remove: (k: string) => baseStorage.remove(k),
      set: async () => {
        throw new Error("disk full")
      },
    }

    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_store_fail",
      storage: failingStorage,
      form: { type: "reply", answer: { q0: "Yes" } },
      onPrompt: async (_proc, c) => {
        if (c.promptCalls.length === 1) {
          c.emitAskCall("call_store_fail", [{ question: "Proceed?", options: ["Yes", "No"] }])
          c.requestElicitation(971, {
            toolCallId: "call_store_fail",
            requestedSchema: elicitationSchema("Proceed?", ["Yes", "No"]),
          })
          await c.waitForReplies(1)
          c.emitToolUpdate("call_store_fail", "ask_question", "completed")
          return { stopReason: "end_turn" }
        }
        c.emitText("Clean follow up!")
        return { stopReason: "end_turn" }
      },
    })

    try {
      const m1 = [msg("user", "Earlier", "u0"), msg("assistant", "Reply", "a0"), msg("user", "Ask now", "u1")]
      bridge.recordPendingContext("ses_store_fail", m1, [])
      const t1 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_store_fail" },
        prompt: m1,
      })
      const c1 = await readAllChunks(t1.stream)

      assert.equal(controls.createdForms.length, 1)
      assert.equal(controls.errors.length, 0)
      assert.deepEqual(controls.replies, [{ id: 971, result: { action: "accept", content: { q1: "1" } } }])
      const toolResult = c1.find((c) => c.type === "tool-result")
      assert.equal(toolResult?.isError, false)
      assert.equal(
        toolResult?.result,
        'User has answered your questions: "Proceed?"="Yes". You can now continue with the user\'s answers in mind.',
      )
      assert.equal(c1.find((c) => c.type === "finish")?.finishReason?.raw, "end_turn")
      assert.equal(warnings.some((w) => /failed to persist session state/.test(String(w[0] ?? ""))), true)

      const m2 = [...m1, msg("assistant", "Asked", "a1"), msg("user", "Follow up", "u2")]
      bridge.recordPendingContext("ses_store_fail", m2, [])
      const t2 = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_store_fail" },
        prompt: m2,
      })
      const c2 = await readAllChunks(t2.stream)

      assertWrappedPrompt(controls.promptTexts[0]!, "prior_conversation", "Ask now")
      assert.equal(controls.promptTexts[1], "Follow up")
      assert.equal(c2.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Clean follow up!")
    } finally {
      console.warn = origWarn
      await bridge.disposeAll()
    }
  })

  it("guards pre- and in-flight form.create aborts cleanly and logs warning when form.create throws", async () => {
    const warnings: any[] = []
    const origWarn = console.warn
    console.warn = (...args: any[]) => {
      warnings.push(args)
    }

    try {
      // 1. Aborting while permission.assert is pending never calls form.create
      {
        const ac = new AbortController()
        const assertStarted = createDeferred()
        const releaseAssert = createDeferred()
        const { bridge, controls } = createQuestionBridgeHarness({
          acpSessionId: "acp_perm_abort",
          form: { type: "pending", id: "should_not_create" },
          permission: {
            assert: async () => {
              assertStarted.resolve()
              await releaseAssert.promise
            },
          },
          onPrompt: async (_proc, c, signal) => {
            c.emitAskCall("call_perm_abort", [{ question: "Go?", options: ["Yes"] }], { pending: true })
            c.requestElicitation(1301, {
              sessionId: "acp_perm_abort",
              toolCallId: "call_perm_abort",
              requestedSchema: elicitationSchema("Go?", ["Yes"]),
            })
            return waitForPromptAbort(signal)
          },
        })

        try {
          const res = await bridge.doStream("gemini-4-carbon", {
            headers: { "x-opencode-session-id": "ses_perm_abort" },
            abortSignal: ac.signal,
            prompt: [{ role: "user", content: [{ type: "text", text: "Go" }] }],
          })
          await withTimeout(assertStarted.promise, "permission.assert started")
          ac.abort()
          releaseAssert.resolve()
          await new Promise((r) => setTimeout(r, 0))
          const chunks = await readAllChunks(res.stream)
          assert.equal(chunks.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
          assert.equal(controls.createdForms.length, 0)
          assert.equal(controls.replies.length, 0)
          assert.equal(controls.errors.length, 0)
        } finally {
          releaseAssert.resolve()
          await bridge.disposeAll()
        }
      }

      // 2. Aborting while form.create is in-flight immediately calls form.cancel for the returned formID
      {
        const ac = new AbortController()
        const createStarted = createDeferred()
        const cancelCalled = createDeferred()
        let finishCreate!: (v: any) => void
        const cancelled: any[] = []
        const { bridge, controls } = createQuestionBridgeHarness({
          acpSessionId: "acp_inflight_abort",
          form: {
            create: async () => {
              createStarted.resolve()
              return await new Promise((resolve) => {
                finishCreate = resolve
              })
            },
            cancel: async (input: any) => {
              cancelled.push(input)
              cancelCalled.resolve()
            },
          },
          onPrompt: async (_proc, c, signal) => {
            c.emitAskCall("call_inflight_abort", [{ question: "Go?", options: ["Yes"] }], { pending: true })
            c.requestElicitation(1302, {
              sessionId: "acp_inflight_abort",
              toolCallId: "call_inflight_abort",
              requestedSchema: elicitationSchema("Go?", ["Yes"]),
            })
            return waitForPromptAbort(signal)
          },
        })

        try {
          const res = await bridge.doStream("gemini-4-carbon", {
            headers: { "x-opencode-session-id": "ses_inflight_abort" },
            abortSignal: ac.signal,
            prompt: [{ role: "user", content: [{ type: "text", text: "Go" }] }],
          })
          await withTimeout(createStarted.promise, "in-flight form.create")
          ac.abort()
          finishCreate({ id: "frm_inflight_1", sessionID: "ses_inflight_abort", title: "Questions", fields: [] })
          const chunks = await readAllChunks(res.stream)
          await withTimeout(cancelCalled.promise, "in-flight form.cancel")
          assert.equal(chunks.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
          assert.deepEqual(cancelled, [{ sessionID: "ses_inflight_abort", formID: "frm_inflight_1" }])
          assert.equal(controls.replies.length, 0)
          assert.equal(controls.errors.length, 0)
        } finally {
          await bridge.disposeAll()
        }
      }

      // 3. form.create throw logs warning before falling back to bullet text
      {
        const { bridge } = createQuestionBridgeHarness({
          acpSessionId: "acp_warn_fb",
          form: { type: "throw", error: "schema rejected by host" },
          onPrompt: async (_proc, c) => {
            c.emitAskCall("call_warn_fb", [{ question: "Pick?", options: ["1"] }], { pending: true })
            c.requestElicitation(1303, {
              sessionId: "acp_warn_fb",
              toolCallId: "call_warn_fb",
              requestedSchema: elicitationSchema("Pick?", ["1"]),
            })
            await c.waitForErrors(1)
            c.emitText("fallback ok")
            return { stopReason: "end_turn" }
          },
        })
        try {
          const res = await bridge.doStream("gemini-4-carbon", {
            headers: { "x-opencode-session-id": "ses_warn_fb" },
            prompt: [{ role: "user", content: [{ type: "text", text: "Go" }] }],
          })
          const chunks = await readAllChunks(res.stream)
          assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "fallback ok")
          assert.equal(warnings.length, 1)
          assert.match(String(warnings[0]?.[0] ?? ""), /session\.form\.create failed/)
        } finally {
          await bridge.disposeAll()
        }
      }

      // 4. form.create rejecting after abort omits -32601/replies and emits no unavailable warning
      {
        const ac = new AbortController()
        const createStarted = createDeferred()
        let rejectCreate!: (err: Error) => void
        const warningsBefore = warnings.length
        const { bridge, controls } = createQuestionBridgeHarness({
          acpSessionId: "acp_reject_after_abort",
          form: {
            create: async () => {
              createStarted.resolve()
              return await new Promise((_resolve, reject) => {
                rejectCreate = reject
              })
            },
          },
          onPrompt: async (_proc, c, signal) => {
            c.emitAskCall("call_reject_abort", [{ question: "Go?", options: ["Yes"] }], { pending: true })
            c.requestElicitation(1304, {
              sessionId: "acp_reject_after_abort",
              toolCallId: "call_reject_abort",
              requestedSchema: elicitationSchema("Go?", ["Yes"]),
            })
            return waitForPromptAbort(signal)
          },
        })

        try {
          const res = await bridge.doStream("gemini-4-carbon", {
            headers: { "x-opencode-session-id": "ses_reject_abort" },
            abortSignal: ac.signal,
            prompt: [{ role: "user", content: [{ type: "text", text: "Go" }] }],
          })
          await withTimeout(createStarted.promise, "in-flight form.create reject")
          ac.abort()
          rejectCreate(new Error("aborted while creating"))
          const chunks = await readAllChunks(res.stream)
          await new Promise((resolve) => setTimeout(resolve, 0))
          assert.equal(chunks.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
          assert.equal(controls.replies.length, 0)
          assert.equal(controls.errors.length, 0)
          assert.equal(warnings.length, warningsBefore)
        } finally {
          await bridge.disposeAll()
        }
      }

      // 5. permission.assert rejecting after abort omits decline/replies and -32601 errors
      {
        const ac = new AbortController()
        const assertStarted = createDeferred()
        let rejectAssert!: (err: Error) => void
        const { bridge, controls } = createQuestionBridgeHarness({
          acpSessionId: "acp_perm_reject_abort",
          form: { type: "pending" },
          permission: {
            assert: () => {
              assertStarted.resolve()
              return new Promise<void>((_resolve, reject) => {
                rejectAssert = reject
              })
            },
          },
          onPrompt: async (_proc, c, signal) => {
            c.requestElicitation(1305, {
              sessionId: "acp_perm_reject_abort",
              requestedSchema: {
                type: "object",
                properties: { confirm: { type: "boolean", title: "Confirm?" } },
              },
            })
            return waitForPromptAbort(signal)
          },
        })

        try {
          const res = await bridge.doStream("gemini-4-carbon", {
            headers: { "x-opencode-session-id": "ses_perm_reject_abort" },
            abortSignal: ac.signal,
            prompt: [{ role: "user", content: [{ type: "text", text: "Go" }] }],
          })
          await withTimeout(assertStarted.promise, "in-flight permission.assert reject")
          ac.abort()
          rejectAssert(new Error("aborted during permission"))
          const chunks = await readAllChunks(res.stream)
          await new Promise((resolve) => setTimeout(resolve, 0))
          assert.equal(chunks.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
          assert.equal(controls.createdForms.length, 0)
          assert.equal(controls.replies.length, 0)
          assert.equal(controls.errors.length, 0)
        } finally {
          await bridge.disposeAll()
        }
      }
    } finally {
      console.warn = origWarn
    }
  })

  it("does not let a synchronous form.cancel throw strand the waiter or produce an error reply after abort", async () => {
    // 1. Registered waiter: aborting the turn invokes cancelFn.
    {
      const ac = new AbortController()
      const createStarted = createDeferred()
      const cancelAttempted = createDeferred()
      let cancelCalls = 0
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: "acp_sync_cancel",
        form: {
          create: async (input: any) => {
            createStarted.resolve()
            return { id: "frm_sync_cancel", sessionID: input.sessionID, title: input.title, metadata: input.metadata, fields: input.fields }
          },
          cancel: () => {
            cancelCalls++
            cancelAttempted.resolve()
            throw new Error("sync cancel boom")
          },
        },
        onPrompt: async (_proc, c, signal) => {
          c.emitAskCall("call_sync_cancel", [{ question: "Proceed?", options: ["Yes"] }], { pending: true })
          c.requestElicitation(305, {
            sessionId: "acp_sync_cancel",
            toolCallId: "call_sync_cancel",
            requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
          })
          return waitForPromptAbort(signal)
        },
      })

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_sync_cancel" },
          abortSignal: ac.signal,
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        await withTimeout(createStarted.promise, "form.create")
        for (let i = 0; i < 5; i++) await new Promise((r) => setImmediate(r))
        assert.equal(cancelCalls, 0)
        ac.abort()
        await withTimeout(cancelAttempted.promise, "sync-throwing form.cancel")
        const chunks = await readAllChunks(res.stream)
        await new Promise((r) => setTimeout(r, 10))
        assert.equal(cancelCalls, 1)
        assert.equal(chunks.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
        assert.equal(controls.errors.length, 0)
        assert.equal(controls.replies.length, 0)
      } finally {
        await bridge.disposeAll()
      }
    }

    // 2. In-flight create: abort lands before create resolves (post-create guard).
    {
      const ac = new AbortController()
      const createStarted = createDeferred()
      const cancelAttempted = createDeferred()
      let finishCreate!: (v: any) => void
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: "acp_sync_cancel_inflight",
        form: {
          create: async () => {
            createStarted.resolve()
            return await new Promise((resolve) => {
              finishCreate = resolve
            })
          },
          cancel: () => {
            cancelAttempted.resolve()
            throw new Error("sync cancel boom")
          },
        },
        onPrompt: async (_proc, c, signal) => {
          c.emitAskCall("call_sync_inflight", [{ question: "Proceed?", options: ["Yes"] }], { pending: true })
          c.requestElicitation(306, {
            sessionId: "acp_sync_cancel_inflight",
            toolCallId: "call_sync_inflight",
            requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
          })
          return waitForPromptAbort(signal)
        },
      })

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_sync_cancel_inflight" },
          abortSignal: ac.signal,
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        await withTimeout(createStarted.promise, "in-flight form.create")
        ac.abort()
        finishCreate({ id: "frm_sync_inflight", sessionID: "ses_sync_cancel_inflight", title: "Questions", fields: [] })
        await withTimeout(cancelAttempted.promise, "in-flight sync-throwing form.cancel")
        const chunks = await readAllChunks(res.stream)
        await new Promise((r) => setTimeout(r, 10))
        // No -32603 from the server-request wrapper: aborted turns stay silent.
        assert.equal(chunks.find((c) => c.type === "finish")?.finishReason?.raw, "cancelled")
        assert.equal(controls.errors.length, 0)
        assert.equal(controls.replies.length, 0)
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  it("does not send the catch-all -32603 reply after the turn aborts, but still does while active", async () => {
    const elicitParams = {
      mode: "form",
      requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
    }

    // Active turn: an escaped handler throw still gets the -32603 reply.
    {
      const started = createDeferred()
      let procRef!: any
      let resolvePrompt!: (v: any) => void
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: "acp_catchall_active",
        form: { type: "reply", answer: { q0: "Yes" } },
        onPrompt: (_proc, _c, signal) => {
          procRef = _proc
          started.resolve()
          return new Promise((resolve, reject) => {
            resolvePrompt = resolve
            signal?.addEventListener("abort", () => {
              const err = new Error("ACP request aborted") as any
              err.name = "AbortError"
              reject(err)
            })
          })
        },
      })
      ;(bridge as any).handleElicitationRequest = async () => {
        throw new Error("boom")
      }

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_catchall_active" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        await withTimeout(started.promise, "prompt started")
        procRef.onServerRequest?.({ id: 909, method: "elicitation/create", params: elicitParams })
        await controls.waitForErrors(1)
        assert.equal(controls.errors[0]?.code, -32603)
        resolvePrompt({ stopReason: "end_turn" })
        await readAllChunks(res.stream)
      } finally {
        await bridge.disposeAll()
      }
    }

    // Aborted turn: the same throw must stay silent (no -32603 after abort).
    {
      const ac = new AbortController()
      const started = createDeferred()
      let procRef!: any
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: "acp_catchall_aborted",
        form: { type: "reply", answer: { q0: "Yes" } },
        onPrompt: (_proc, _c, signal) => {
          procRef = _proc
          started.resolve()
          return new Promise((_resolve, reject) => {
            signal?.addEventListener("abort", () => {
              const err = new Error("ACP request aborted") as any
              err.name = "AbortError"
              reject(err)
            })
          })
        },
      })
      ;(bridge as any).handleElicitationRequest = async () => {
        throw new Error("boom")
      }

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_catchall_aborted" },
          abortSignal: ac.signal,
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        await withTimeout(started.promise, "prompt started")
        ac.abort()
        await readAllChunks(res.stream)
        procRef.onServerRequest?.({ id: 910, method: "elicitation/create", params: elicitParams })
        await new Promise((r) => setTimeout(r, 20))
        assert.equal(controls.errors.length, 0)
        assert.equal(controls.replies.length, 0)
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  it("resolves pending form waiters as unavailable when the form event stream dies mid-wait", async () => {
    let bridgeRef!: Bridge
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_mid_death",
      form: {
        type: "pending",
        id: "frm_mid_death",
        onCreate: () => {
          setTimeout(() => bridgeRef.onFormEventStreamDisabled(), 0)
        },
      },
      onPrompt: async (_proc, c) => {
        c.emitAskCall("call_mid_death", [{ question: "Proceed?", options: ["Yes"] }], { pending: true })
        c.requestElicitation(307, {
          sessionId: "acp_mid_death",
          toolCallId: "call_mid_death",
          requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
        })
        await c.waitForErrors(1)
        c.emitText("Proceed?\n- [1] Yes")
        return { stopReason: "end_turn" }
      },
    })
    bridgeRef = bridge

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_mid_death" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.errors[0]?.code, -32601)
      assert.equal(controls.replies.length, 0)
      // The orphaned host form is cancelled, not left presented.
      assert.deepEqual(controls.cancelledForms, [{ sessionID: "ses_mid_death", formID: "frm_mid_death" }])
      assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Proceed?\n- [1] Yes")
      const result = chunks.find((c) => c.type === "tool-result")
      assert.equal(result?.isError, false)
      assert.equal(result?.result, "Waiting for user response.")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("falls back to unavailable on a form.replied with a malformed answer instead of a hollow accept", async () => {
    let bridgeRef!: Bridge
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_malformed_reply",
      form: {
        create: async (input: any) => {
          const info = { id: "frm_malformed", sessionID: input.sessionID, title: input.title, metadata: input.metadata, fields: input.fields }
          setTimeout(() => {
            bridgeRef.handleEvent({
              id: "evt_malformed",
              created: Date.now(),
              type: "form.replied",
              data: { id: "frm_malformed", sessionID: input.sessionID, answer: "not-an-object" },
            })
          }, 0)
          return info
        },
      },
      onPrompt: async (_proc, c) => {
        c.emitAskCall("call_malformed", [{ question: "Proceed?", options: ["Yes"] }], { pending: true })
        c.requestElicitation(308, {
          sessionId: "acp_malformed_reply",
          toolCallId: "call_malformed",
          requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
        })
        await c.waitForErrors(1)
        c.emitText("Proceed?\n- [1] Yes")
        return { stopReason: "end_turn" }
      },
    })
    bridgeRef = bridge

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_malformed_reply" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.errors[0]?.code, -32601)
      assert.equal(controls.replies.length, 0)
      assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Proceed?\n- [1] Yes")
      assert.equal(chunks.find((c) => c.type === "tool-result")?.result, "Waiting for user response.")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("cancels the just-created form and falls back when the form stream dies during form.create", async () => {
    let bridgeRef!: Bridge
    const cancelled: any[] = []
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_death_inflight",
      form: {
        create: async (input: any) => {
          // Stream dies while create is in flight, before waiter registration.
          bridgeRef.onFormEventStreamDisabled()
          return { id: "frm_death_inflight", sessionID: input.sessionID, title: input.title, metadata: input.metadata, fields: input.fields }
        },
        cancel: async (input: any) => {
          cancelled.push(input)
        },
      },
      onPrompt: async (_proc, c) => {
        c.emitAskCall("call_death_inflight", [{ question: "Proceed?", options: ["Yes"] }], { pending: true })
        c.requestElicitation(311, {
          sessionId: "acp_death_inflight",
          toolCallId: "call_death_inflight",
          requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
        })
        await c.waitForErrors(1)
        c.emitText("Proceed?\n- [1] Yes")
        return { stopReason: "end_turn" }
      },
    })
    bridgeRef = bridge

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_death_inflight" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.deepEqual(cancelled, [{ sessionID: "ses_death_inflight", formID: "frm_death_inflight" }])
      assert.equal(controls.errors[0]?.code, -32601)
      assert.equal(controls.replies.length, 0)
      assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Proceed?\n- [1] Yes")
      assert.equal(chunks.find((c) => c.type === "tool-result")?.result, "Waiting for user response.")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("attributes dismissal to the open ask entry when the elicitation toolCallId is unregistered", async () => {
    let resolvePrompt!: (v: any) => void
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_unknown_id",
      form: { type: "cancel" },
      onPrompt: (_proc, c) => {
        c.resolveCancel = () => {
          queueMicrotask(() => {
            c.emitToolUpdate("call_open_entry", "ask_question", "failed")
            resolvePrompt({ stopReason: "cancelled" })
          })
        }
        c.emitAskCall("call_open_entry", [{ question: "Proceed?", options: ["Yes", "No"] }], { pending: true })
        c.requestElicitation(312, {
          sessionId: "acp_unknown_id",
          toolCallId: "call_not_registered",
          requestedSchema: elicitationSchema("Proceed?", ["Yes", "No"]),
        })
        return new Promise((resolve) => {
          resolvePrompt = resolve
        })
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_unknown_id" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.replies.length, 0)
      assert.deepEqual(controls.cancels, ["session/cancel"])
      const result = chunks.find((c) => c.type === "tool-result")
      assert.equal(result?.isError, true)
      assert.equal(result?.result, DISMISSED_QUESTION_MESSAGE)
    } finally {
      await bridge.disposeAll()
    }
  })

  it("caps buffered fallback text for a pending ask entry", async () => {
    const { bridge, controls } = createQuestionBridgeHarness({
      acpSessionId: "acp_buffer_cap",
      form: { type: "reply", answer: { q0: "1" } },
      onPrompt: async (_proc, c) => {
        c.emitAskCall("call_buffer_cap", [{ question: "Pick?", options: ["1"] }], { pending: true })
        c.emitText("x".repeat(40_000))
        return { stopReason: "end_turn" }
      },
    })

    try {
      const res = await bridge.doStream("gemini-4-carbon", {
        headers: { "x-opencode-session-id": "ses_buffer_cap" },
        prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
      })
      const chunks = await readAllChunks(res.stream)

      assert.equal(controls.createdForms.length, 0)
      const flushed = chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join("")
      assert.equal(flushed.length, 32_768)
      const result = chunks.find((c) => c.type === "tool-result")
      assert.equal(result?.isError, false)
      assert.equal(result?.result, "Waiting for user response.")
    } finally {
      await bridge.disposeAll()
    }
  })

  it("handles concurrent pending ask_question calls cleanly and isolates out-of-order elicitation text", async () => {
    // 1. Two open ask_question calls with unavailable forms flush both buffered texts in order and settle both tools.
    {
      const { bridge } = createQuestionBridgeHarness({
        acpSessionId: "acp_two_fb",
        form: "missing",
        onPrompt: async (_proc, c) => {
          c.emitAskCall("call_two_1", [{ question: "Q1?", options: ["A"] }], { pending: true })
          c.emitText("Text 1\n")
          c.emitAskCall("call_two_2", [{ question: "Q2?", options: ["B"] }], { pending: true })
          c.emitText("Text 2\n")
          return { stopReason: "end_turn" }
        },
      })
      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_two_fb" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask both" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Text 1\nText 2\n")
        const results = chunks.filter((c) => c.type === "tool-result")
        assert.equal(results.length, 2)
        assert.deepEqual(
          results.map((r) => [r.toolCallId, r.result, r.isError]),
          [
            ["call_two_1", "Waiting for user response.", false],
            ["call_two_2", "Waiting for user response.", false],
          ],
        )
      } finally {
        await bridge.disposeAll()
      }
    }

    // 1b. Two concurrent pending ask_question calls with forms enabled are each
    // answered through their own elicitation/create, sequentially in FIFO order.
    {
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: "acp_two_elicit",
        form: {
          type: "reply",
          answer: (seq) => (seq === 1 ? { q0: "A" } : { q0: "B" }),
        },
        onPrompt: async (_proc, c) => {
          c.emitAskCall("call_seq_1", [{ question: "First?", options: ["A"] }], { pending: true })
          c.emitText("First fallback\n")
          c.requestElicitation(1401, {
            sessionId: "acp_two_elicit",
            toolCallId: "call_seq_1",
            requestedSchema: {
              type: "object",
              properties: { q1: { type: "string", title: "First?", oneOf: [{ const: "A", title: "A" }] } },
            },
          })
          await c.waitForReplies(1)
          c.emitAskCall("call_seq_2", [{ question: "Second?", options: ["B"] }], { pending: true })
          c.emitText("Second fallback\n")
          c.requestElicitation(1402, {
            sessionId: "acp_two_elicit",
            toolCallId: "call_seq_2",
            requestedSchema: {
              type: "object",
              properties: { q1: { type: "string", title: "Second?", oneOf: [{ const: "B", title: "B" }] } },
            },
          })
          await c.waitForReplies(2)
          c.emitToolUpdate("call_seq_1", "ask_question", "completed")
          c.emitToolUpdate("call_seq_2", "ask_question", "completed")
          c.emitText("Both done!")
          return { stopReason: "end_turn" }
        },
      })
      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_two_elicit" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask two" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        assert.equal(controls.promptCalls.length, 1)
        assert.equal(controls.createdForms.length, 2)
        assert.deepEqual(controls.promptTexts, ["Ask two"])
        assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Both done!")
        const results = chunks.filter((c) => c.type === "tool-result")
        assert.equal(results.length, 2)
        assert.equal(results[0]?.isError, false)
        assert.equal(results[1]?.isError, false)
        assert.match(String(results[0]?.result), /"First\?"="A"/)
        assert.match(String(results[1]?.result), /"Second\?"="B"/)
      } finally {
        await bridge.disposeAll()
      }
    }

    // 2. Out-of-order elicitation before status:"pending" suppresses pre-elicitation bullet text, streams live text after, and never triggers legacy loop.
    {
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: "acp_ooo",
        form: { type: "reply", answer: { q0: "Yes" } },
        onPrompt: async (_proc, c) => {
          c.emitAskCall("call_ooo", [{ question: "Confirm?", options: ["Yes", "No"] }], { pending: false })
          c.emitText("Duplicate bullet text\n")
          c.requestElicitation(1301, {
            toolCallId: "call_ooo",
            requestedSchema: elicitationSchema("Confirm?", ["Yes"]),
          })
          await c.waitForReplies(1)
          // Late status:"pending" after elicitation already settled must not re-buffer subsequent live text or re-prompt.
          c.emitToolUpdate("call_ooo", "ask_question", "pending")
          c.emitText("Live post-answer prose.")
          c.emitToolUpdate("call_ooo", "ask_question", "completed")
          return { stopReason: "end_turn" }
        },
      })
      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_ooo" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        assert.equal(controls.promptCalls.length, 1)
        assert.equal(controls.createdForms.length, 1)
        assert.equal(chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""), "Live post-answer prose.")
        assert.equal(chunks.find((c) => c.type === "tool-result")?.isError, false)
      } finally {
        await bridge.disposeAll()
      }
    }

    // 3. Reordered schema properties (q2 before q1) still pair Q&A summary labels accurately.
    {
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: "acp_reorder",
        form: { type: "reply", answer: { q0: "Fast", q1: "Blue" } },
        onPrompt: async (_proc, c) => {
          c.emitAskCall("call_reorder", [
            { question: "Color?", header: "Color", options: ["Red", "Blue"] },
            { question: "Speed?", header: "Speed", options: ["Fast", "Slow"] },
          ])
          c.requestElicitation(1302, {
            toolCallId: "call_reorder",
            requestedSchema: {
              type: "object",
              properties: {
                q2: { type: "string", title: "Speed?", oneOf: [{ const: "1", title: "Fast" }, { const: "2", title: "Slow" }] },
                q1: { type: "string", title: "Color?", oneOf: [{ const: "1", title: "Red" }, { const: "2", title: "Blue" }] },
              },
            },
          })
          await c.waitForReplies(1)
          c.emitToolUpdate("call_reorder", "ask_question", "completed")
          return { stopReason: "end_turn" }
        },
      })
      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_reorder" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        assert.deepEqual(controls.replies, [{ id: 1302, result: { action: "accept", content: { q2: "1", q1: "2" } } }])
        assert.equal(
          chunks.find((c) => c.type === "tool-result")?.result,
          'User has answered your questions: "Speed?"="Fast", "Color?"="Blue". You can now continue with the user\'s answers in mind.',
        )
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  it("transitions open ask_question to text fallback on empty schema or unsupported mode without status:pending", async () => {
    for (const kind of ["empty_schema", "unsupported_mode"] as const) {
      const callId = `call_${kind}`
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: `acp_${kind}`,
        form: { type: "pending" },
        onPrompt: async (_proc, c) => {
          c.emitAskCall(callId, [{ question: "Go?", options: ["Yes"] }])
          c.emitText("Pre-elicit bullet\n")
          c.requestElicitation(
            kind === "empty_schema" ? 1401 : 1402,
            kind === "empty_schema"
              ? {
                  sessionId: `acp_${kind}`,
                  toolCallId: callId,
                  requestedSchema: {},
                }
              : {
                  sessionId: `acp_${kind}`,
                  toolCallId: callId,
                  mode: "url",
                  url: "https://example.com",
                },
          )
          await c.waitForErrors(1)
          c.emitText("Post-elicit bullet")
          return { stopReason: "end_turn" }
        },
      })

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": `ses_${kind}` },
          prompt: [{ role: "user", content: [{ type: "text", text: "Go" }] }],
        })
        const chunks = await readAllChunks(res.stream)

        assert.equal(controls.createdForms.length, 0)
        assert.equal(controls.errors.length, 1)
        assert.equal(controls.errors[0]?.code, -32601)
        assert.equal(
          chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""),
          "Pre-elicit bullet\nPost-elicit bullet",
        )
        const result = chunks.find((c) => c.type === "tool-result")
        assert.equal(result?.toolName, "question")
        assert.equal(result?.isError, false)
        assert.equal(result?.result, "Waiting for user response.")
      } finally {
        await bridge.disposeAll()
      }
    }
  })
})

describe("Bridge unified tool resolution and hard-stop fallback flushing", () => {
  it("resolves dismissed+completed and answered+cancelled consistently via shared tool-result resolver", async () => {
    // 1. Dismissed question whose ACP server still sends terminal status:"completed" remains an error.
    {
      const { bridge } = createQuestionBridgeHarness({
        form: { type: "cancel" },
        onPrompt: (_proc, controls) =>
          new Promise((resolve) => {
            controls.resolveCancel = () => {
              queueMicrotask(() => {
                controls.emitToolUpdate("call_dc", "ask_question", "completed", {
                  content: [{ type: "text", text: "A1: User Skipped" }],
                })
                resolve({ stopReason: "cancelled" })
              })
            }
            controls.emitAskCall("call_dc", [{ question: "Proceed?", options: ["Yes"] }])
            controls.requestElicitation(1001, {
              toolCallId: "call_dc",
              requestedSchema: elicitationSchema("Proceed?", ["Yes"]),
            })
          }),
      })
      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_dc" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        const result = chunks.find((c) => c.type === "tool-result")
        assert.equal(result?.isError, true)
        assert.equal(result?.result, DISMISSED_QUESTION_MESSAGE)
      } finally {
        await bridge.disposeAll()
      }
    }

    // 2. Answered question whose ACP server sends terminal status:"cancelled" preserves answer summary.
    {
      const answered = createDeferred()
      const { bridge } = createQuestionBridgeHarness({
        form: { type: "reply", answer: { q0: "Yes" } },
        onPrompt: async (_proc, controls) => {
          controls.emitAskCall("call_ac", [{ question: "Confirm?", options: ["Yes"] }])
          controls.requestElicitation(1002, {
            toolCallId: "call_ac",
            requestedSchema: elicitationSchema("Confirm?", ["Yes"]),
          })
          await controls.waitForReplies(1)
          answered.resolve()
          controls.emitToolUpdate("call_ac", "ask_question", "cancelled")
          return { stopReason: "end_turn" }
        },
      })
      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_ac" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        await withTimeout(answered.promise, "answered elicitation")
        const result = chunks.find((c) => c.type === "tool-result")
        assert.equal(result?.isError, false)
        assert.equal(
          result?.result,
          'User has answered your questions: "Confirm?"="Yes". You can now continue with the user\'s answers in mind.',
        )
      } finally {
        await bridge.disposeAll()
      }
    }
  })

  it("flushes buffered fallback text on hard-stop error and quota while suppressing it on cancel", async () => {
    for (const stopKind of ["error", "quota", "cancelled"] as const) {
      const { bridge } = createQuestionBridgeHarness({
        onPrompt: async (_proc, c) => {
          c.emitAskCall(`call_fb_${stopKind}`, [{ question: "Choose?", options: ["A"] }], { pending: true })
          c.emitText("Choose?\n- [1] A")
          if (stopKind === "quota") {
            c.emitText("RESOURCE_" + "EXHAUSTED: limit hit")
            return { stopReason: "end_turn" }
          }
          if (stopKind === "error") {
            throw new Error("socket lost")
          }
          return { stopReason: "cancelled" }
        },
      })

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": `ses_fb_${stopKind}` },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask" }] }],
        })
        const chunks = await readAllChunks(res.stream)
        const deltas = chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join("")
        if (stopKind === "error") {
          assert.equal(deltas, "Choose?\n- [1] A")
        } else if (stopKind === "quota") {
          assert.equal(deltas.startsWith("Choose?\n- [1] A"), true)
          assert.match(deltas, /limit hit$/)
        } else {
          assert.equal(deltas, "")
        }
      } finally {
        await bridge.disposeAll()
      }
    }
  })
})

describe("agy elicitation wire fixture", () => {
  it("replays sanitized agy acp 1.5.22 wire captures and pins bridge form/event handling", async () => {
    const wireFixture = JSON.parse(
      fs.readFileSync(new URL("./fixtures/agy-elicitation-wire.json", import.meta.url), "utf8"),
    )

    const assertValidFormCreateInput = (input: any) => {
      const topKeys = new Set(["sessionID", "id", "title", "metadata", "fields"])
      for (const k of Object.keys(input ?? {})) {
        assert.equal(topKeys.has(k), true, `Unexpected Form.CreatePayload key: ${k}`)
      }
      assert.equal(typeof input?.sessionID, "string")
      assert.equal(typeof input?.title, "string")
      assert.equal(Array.isArray(input?.fields), true)
      const baseKeys = ["key", "title", "description", "required", "hidden", "when", "type"]
      const keysByType: Record<string, Set<string>> = {
        string: new Set([...baseKeys, "format", "minLength", "maxLength", "pattern", "placeholder", "default", "options", "custom"]),
        multiselect: new Set([...baseKeys, "options", "minItems", "maxItems", "custom", "default"]),
        boolean: new Set([...baseKeys, "default"]),
        number: new Set([...baseKeys, "minimum", "maximum", "default"]),
        integer: new Set([...baseKeys, "minimum", "maximum", "default"]),
      }
      for (const field of input.fields) {
        const allowed = keysByType[field?.type]
        assert.ok(allowed, `Invalid Form.Field type: ${String(field?.type)}`)
        for (const k of Object.keys(field)) {
          assert.equal(allowed.has(k), true, `Unexpected field key ${k} on type=${field.type}`)
        }
        assert.equal(typeof field.key, "string")
        if (field.options !== undefined) {
          assert.equal(Array.isArray(field.options), true)
          for (const opt of field.options) {
            assert.equal(typeof opt?.value, "string")
            assert.equal(typeof opt?.label, "string")
            for (const ok of Object.keys(opt)) {
              assert.equal(ok === "value" || ok === "label" || ok === "description", true)
            }
          }
        }
      }
    }

    // 1. Captured 3-question elicitation/create trace with string JSON-RPC ID and OpenCode V2 Form.Info/form.replied
    {
      const trace = wireFixture.threeQuestionAccept
      const validatedPayloads: any[] = []
      let bridgeRef!: Bridge

      const harness = createQuestionBridgeHarness({
        acpSessionId: trace.sessionId,
        form: {
          create: async (input: any) => {
            assertValidFormCreateInput(input)
            validatedPayloads.push(input)
            const info = { ...trace.openCodeHost.formInfo, fields: input.fields }
            setTimeout(() => {
              bridgeRef.handleEvent(trace.openCodeHost.repliedEvent)
            }, 0)
            return info
          },
        },
        onPrompt: async (proc, c) => {
          for (const upd of trace.updatesBeforeElicit) {
            proc.onUpdate?.({ update: upd })
          }
          proc.onServerRequest?.(trace.elicitationRequest)
          await c.waitForReplies(1)
          for (const upd of trace.updatesAfterReply) {
            proc.onUpdate?.({ update: upd })
          }
          return trace.promptResult
        },
      })
      bridgeRef = harness.bridge

      try {
        const res = await harness.bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": trace.openCodeHost.openCodeSessionId },
          prompt: [{ role: "user", content: [{ type: "text", text: "Ask 3 questions" }] }],
        })
        const chunks = await readAllChunks(res.stream)

        assert.equal(validatedPayloads.length, 1)
        assert.deepEqual(harness.controls.replies, [trace.expectedAcpReply])
        const toolResult = chunks.find((c) => c.type === "tool-result")
        assert.equal(toolResult?.toolName, "question")
        assert.equal(toolResult?.isError, false)
        assert.equal(
          toolResult?.result,
          'User has answered your questions: "Color?"="Blue", "Tags?"="Alpha, Gamma, custom write-in text", "Priority?"="(Recommended) Normal". You can now continue with the user\'s answers in mind.',
        )
        assert.equal(
          chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""),
          "A1: Blue\nA2: Alpha, Gamma, custom write-in text\nA3: (Recommended) Normal",
        )
      } finally {
        await harness.bridge.disposeAll()
      }
    }

    // 2. Captured direct tool_call(status: "pending") + args/rawInput + -32601 fallback bullet trace
    {
      const trace = wireFixture.directPendingToolCallFallback
      const { bridge, controls } = createQuestionBridgeHarness({
        acpSessionId: trace.sessionId,
        form: "missing",
        onPrompt: async (proc, c) => {
          for (const upd of trace.updatesBeforeElicit) {
            proc.onUpdate?.({ update: upd })
          }
          proc.onServerRequest?.(trace.elicitationRequest)
          await c.waitForErrors(1)
          for (const upd of trace.updatesAfterError) {
            proc.onUpdate?.({ update: upd })
          }
          return trace.promptResult
        },
      })

      try {
        const res = await bridge.doStream("gemini-4-carbon", {
          headers: { "x-opencode-session-id": "ses_wire_fb" },
          prompt: [{ role: "user", content: [{ type: "text", text: "Fallback" }] }],
        })
        const chunks = await readAllChunks(res.stream)

        assert.equal(controls.errors.length, 1)
        assert.equal(controls.errors[0]?.id, trace.expectedAcpError.id)
        assert.equal(controls.errors[0]?.code, trace.expectedAcpError.code)
        assert.equal(
          chunks.filter((c) => c.type === "text-delta").map((c) => c.delta).join(""),
          trace.updatesAfterError[0].content.text,
        )
        const toolResult = chunks.find((c) => c.type === "tool-result")
        assert.equal(toolResult?.toolName, "question")
        assert.equal(toolResult?.isError, false)
        assert.equal(toolResult?.result, "Waiting for user response.")
        // The -32601 bullet fallback closes its text block before tool-result.
        const textEndIdx = chunks.findIndex((c) => c.type === "text-end")
        const resultIdx = chunks.findIndex((c) => c.type === "tool-result")
        assert.equal(textEndIdx !== -1 && textEndIdx < resultIdx, true)
      } finally {
        await bridge.disposeAll()
      }
    }
  })
})

describe("subscribeBridgeEvents", () => {
  type StreamAttemptCtx = { attempt: number; signal: AbortSignal; types: readonly string[] }
  type StreamHandler = (info: StreamAttemptCtx) => any

  const waitForAbortDone = (signal: AbortSignal): Promise<IteratorResult<any>> =>
    new Promise<IteratorResult<any>>((resolve) => {
      if (signal.aborted) resolve({ value: undefined, done: true })
      else signal.addEventListener("abort", () => resolve({ value: undefined, done: true }), { once: true })
    })

  const flushTurn = () => new Promise<void>((r) => setImmediate(r))

  const idleEventStream = (signal: AbortSignal) => ({
    [Symbol.asyncIterator]: () => ({
      next: () => waitForAbortDone(signal),
    }),
  })

  const onceEventStream = (evt: any, signal: AbortSignal, after?: () => Promise<IteratorResult<any>>) => {
    let step = 0
    return {
      [Symbol.asyncIterator]: () => ({
        next: async () => {
          if (step++ === 0) return { value: evt, done: false }
          return after ? await after() : await waitForAbortDone(signal)
        },
      }),
    }
  }

  const failingStream = (err: unknown) => ({
    [Symbol.asyncIterator]: () => ({
      next: async () => {
        throw err
      },
    }),
  })

  const isExactEventTypes = (types: readonly string[], expected: readonly string[]) =>
    types.length === expected.length && expected.every((t, i) => types[i] === t)

  function createEventCtx(handlers: { session?: StreamHandler; form?: StreamHandler }) {
    const attempts = { session: 0, form: 0 }
    const seenTypes: { session: string[][]; form: string[][] } = { session: [], form: [] }
    const ctx = {
      event: {
        subscribe: ({ types, signal }: { types: readonly string[]; signal: AbortSignal }) => {
          const isSession = isExactEventTypes(types, SESSION_EVENT_TYPES)
          const isForm = isExactEventTypes(types, FORM_EVENT_TYPES)
          assert.ok(isSession !== isForm, `Unexpected event types: ${JSON.stringify(types)}`)
          const stream = isSession ? "session" : "form"
          const attempt = ++attempts[stream]
          seenTypes[stream].push([...types])
          const handler = handlers[stream]
          return handler ? handler({ attempt, signal, types }) : idleEventStream(signal)
        },
      },
    }
    return { ctx, attempts, seenTypes }
  }

  async function withWarnCapture(
    fn: (tools: {
      warnings: any[][]
      waitForWarn: (predicate: (args: any[]) => boolean, label: string) => Promise<void>
    }) => Promise<void>,
  ): Promise<void> {
    const warnings: any[][] = []
    const waiters: Array<{ predicate: (args: any[]) => boolean; resolve: () => void }> = []
    const origWarn = console.warn
    console.warn = (...args: any[]) => {
      warnings.push(args)
      for (let i = waiters.length - 1; i >= 0; i--) {
        if (waiters[i]!.predicate(args)) {
          waiters[i]!.resolve()
          waiters.splice(i, 1)
        }
      }
    }
    const waitForWarn = (predicate: (args: any[]) => boolean, label: string) => {
      if (warnings.some(predicate)) return Promise.resolve()
      const deferred = createDeferred()
      waiters.push({ predicate, resolve: deferred.resolve })
      return withTimeout(deferred.promise, label)
    }
    try {
      await fn({ warnings, waitForWarn })
    } finally {
      console.warn = origWarn
    }
  }

  it("pins exact session and form event-type wire literals", () => {
    assert.deepEqual([...SESSION_EVENT_TYPES], [
      "session.execution.interrupted",
      "session.execution.failed",
      "session.deleted",
    ])
    assert.deepEqual([...FORM_EVENT_TYPES], ["form.replied", "form.cancelled"])
  })

  it("isolates unsupported form event types while transient session startup failures recover", async () => {
    await withWarnCapture(async ({ warnings, waitForWarn }) => {
      const handled: any[] = []
      const deletedDelivered = createDeferred()
      const ac = new AbortController()
      const { ctx, attempts, seenTypes } = createEventCtx({
        form: () => failingStream(new Error("unknown event type: form.replied")),
        session: ({ attempt, signal }) =>
          attempt === 1
            ? failingStream(new Error("ECONNRESET startup transient"))
            : onceEventStream({ type: "session.deleted", data: { sessionID: "ses_live" } }, signal),
      })

      try {
        subscribeBridgeEvents(
          ctx,
          {
            disposed: false,
            handleEvent: (evt: any) => {
              handled.push(evt)
              if (evt?.type === "session.deleted") deletedDelivered.resolve()
            },
          },
          ac.signal,
          { retryBaseMs: 5, maxRetries: 2, minHealthyMs: 500 },
        )
        await waitForWarn(
          (w) => String(w[0] ?? "").includes("event subscription disabled") && w[1]?.stream === "form",
          "form disabled warning",
        )
        await withTimeout(deletedDelivered.promise, "session.deleted delivery")
        ac.abort()

        assert.deepEqual(seenTypes.session[0], [
          "session.execution.interrupted",
          "session.execution.failed",
          "session.deleted",
        ])
        assert.equal(attempts.form, 1)
        assert.equal(attempts.session, 2)
        assert.deepEqual(handled, [{ type: "session.deleted", data: { sessionID: "ses_live" } }])
        assert.equal(
          warnings.filter((w) => String(w[0] ?? "").includes("event subscription error") && w[1]?.stream === "form").length,
          1,
        )
        assert.equal(
          warnings.filter((w) => String(w[0] ?? "").includes("event subscription disabled") && w[1]?.stream === "form")
            .length,
          1,
        )
      } finally {
        ac.abort()
      }
    })
  })

  it("bounds flapping form subscription retries at maxRetries", async () => {
    await withWarnCapture(async ({ warnings, waitForWarn }) => {
      const handled: any[] = []
      let disabledCalls = 0
      const ac = new AbortController()
      const { ctx, attempts } = createEventCtx({
        form: ({ attempt, signal }) =>
          onceEventStream(
            { type: "form.replied", data: { id: `f_${attempt}`, sessionID: "s1", answer: {} } },
            signal,
            async () => {
              throw new Error("stream reset")
            },
          ),
      })

      try {
        subscribeBridgeEvents(
          ctx,
          {
            disposed: false,
            handleEvent: (evt: any) => handled.push(evt),
            onFormEventStreamDisabled: () => {
              disabledCalls++
            },
          },
          ac.signal,
          { retryBaseMs: 0, maxRetries: 2, minHealthyMs: 1_000 },
        )
        await waitForWarn(
          (w) => String(w[0] ?? "").includes("event subscription gave up"),
          "flapping stream gave-up warning",
        )
        await flushTurn()
        ac.abort()

        // Initial attempt + 2 retries = 3 attempts max.
        assert.equal(attempts.form, 3)
        assert.equal(handled.length, 3)
        assert.equal(warnings.filter((w) => String(w[0] ?? "").includes("event subscription error")).length, 3)
        const gaveUpWarnings = warnings.filter((w) => String(w[0] ?? "").includes("event subscription gave up"))
        assert.equal(gaveUpWarnings.length, 1)
        assert.deepEqual(gaveUpWarnings[0]?.[1], { stream: "form", retries: 2 })
        // Give-up must latch the bridge so forms degrade instead of hanging.
        assert.equal(disabledCalls, 1)
      } finally {
        ac.abort()
      }
    })
  })

  it("resets the retry budget for long-lived healthy form streams", async () => {
    await withWarnCapture(async () => {
      const handled: any[] = []
      const reachedFourth = createDeferred()
      const ac = new AbortController()
      const { ctx, attempts } = createEventCtx({
        form: ({ attempt, signal }) =>
          onceEventStream(
            { type: "form.replied", data: { id: `fh_${attempt}`, sessionID: "s1", answer: {} } },
            signal,
            attempt < 4
              ? async () => {
                  await new Promise((r) => setTimeout(r, 20))
                  throw new Error("periodic idle disconnect")
                }
              : undefined,
          ),
      })

      try {
        subscribeBridgeEvents(
          ctx,
          {
            disposed: false,
            handleEvent: (evt: any) => {
              handled.push(evt)
              if (handled.length >= 4) reachedFourth.resolve()
            },
          },
          ac.signal,
          { retryBaseMs: 5, maxRetries: 1, minHealthyMs: 10 },
        )
        await withTimeout(reachedFourth.promise, "4th healthy stream event")
        ac.abort()

        assert.equal(attempts.form, 4)
        assert.equal(handled.length, 4)
      } finally {
        ac.abort()
      }
    })
  })

  it("recovers transient form startup failures with bounded backoff", async () => {
    await withWarnCapture(async ({ warnings }) => {
      const handled: any[] = []
      const recovered = createDeferred()
      const ac = new AbortController()
      const repliedEvt = {
        id: "evt_rec",
        created: 1765572830000,
        type: "form.replied",
        data: { id: "frm_rec", sessionID: "s1", answer: { q0: "Yes" } },
      }
      const { ctx, attempts } = createEventCtx({
        form: ({ attempt, signal }) =>
          attempt === 1 ? failingStream(new Error("ECONNRESET startup transient")) : onceEventStream(repliedEvt, signal),
      })

      try {
        subscribeBridgeEvents(
          ctx,
          {
            disposed: false,
            handleEvent: (evt: any) => {
              handled.push(evt)
              recovered.resolve()
            },
          },
          ac.signal,
          { retryBaseMs: 5, maxRetries: 2, minHealthyMs: 500 },
        )
        await withTimeout(recovered.promise, "recovered form.replied event")
        ac.abort()

        assert.equal(attempts.form, 2)
        assert.deepEqual(handled, [repliedEvt])
        assert.equal(warnings.length, 1)
        assert.equal(warnings[0]?.[1]?.stream, "form")
      } finally {
        ac.abort()
      }
    })
  })

  it("delivers session events when event.subscribe returns a Promise of an async iterable", async () => {
    const handled: any[] = []
    const delivered = createDeferred()
    const ac = new AbortController()
    const { ctx } = createEventCtx({
      session: async ({ signal }) =>
        onceEventStream({ type: "session.deleted", data: { sessionID: "ses_promise" } }, signal),
    })

    try {
      subscribeBridgeEvents(
        ctx,
        {
          disposed: false,
          handleEvent: (evt: any) => {
            handled.push(evt)
            delivered.resolve()
          },
        },
        ac.signal,
        { retryBaseMs: 5, maxRetries: 2, minHealthyMs: 500 },
      )
      await withTimeout(delivered.promise, "session.deleted via Promise subscribe")
      ac.abort()
      assert.deepEqual(handled, [{ type: "session.deleted", data: { sessionID: "ses_promise" } }])
    } finally {
      ac.abort()
    }
  })

  it("resubscribes after normal iterator completion instead of dying silently", async () => {
    await withWarnCapture(async ({ warnings }) => {
      const handled: any[] = []
      const secondDelivered = createDeferred()
      const ac = new AbortController()
      const { ctx, attempts } = createEventCtx({
        session: ({ attempt, signal }) =>
          onceEventStream(
            { type: "session.deleted", data: { sessionID: `ses_done_${attempt}` } },
            signal,
            // Attempt 1 ends normally (host closed the stream); attempt 2 idles after its event.
            attempt === 1 ? async () => ({ value: undefined, done: true }) : undefined,
          ),
      })

      try {
        subscribeBridgeEvents(
          ctx,
          {
            disposed: false,
            handleEvent: (evt: any) => {
              handled.push(evt)
              if (handled.length >= 2) secondDelivered.resolve()
            },
          },
          ac.signal,
          { retryBaseMs: 5, maxRetries: 2, minHealthyMs: 500 },
        )
        await withTimeout(secondDelivered.promise, "session event after normal stream completion")
        ac.abort()
        assert.equal(attempts.session, 2)
        assert.deepEqual(
          handled.map((e) => e.data.sessionID),
          ["ses_done_1", "ses_done_2"],
        )
        assert.equal(warnings.some((w) => String(w[0] ?? "").includes("event subscription ended")), true)
      } finally {
        ac.abort()
      }
    })
  })

  it("retries the session stream when its error merely mentions an unknown event type", async () => {
    await withWarnCapture(async () => {
      const handled: any[] = []
      const delivered = createDeferred()
      const ac = new AbortController()
      const { ctx, attempts } = createEventCtx({
        session: ({ attempt, signal }) =>
          attempt === 1
            ? failingStream(new Error("unknown event type: session.deleted"))
            : onceEventStream({ type: "session.deleted", data: { sessionID: "ses_retry" } }, signal),
      })

      try {
        subscribeBridgeEvents(
          ctx,
          {
            disposed: false,
            handleEvent: (evt: any) => {
              handled.push(evt)
              delivered.resolve()
            },
          },
          ac.signal,
          { retryBaseMs: 5, maxRetries: 2, minHealthyMs: 500 },
        )
        await withTimeout(delivered.promise, "session.deleted after unknown-type transient")
        ac.abort()
        assert.equal(attempts.session, 2)
        assert.deepEqual(handled, [{ type: "session.deleted", data: { sessionID: "ses_retry" } }])
      } finally {
        ac.abort()
      }
    })
  })

  it("does not permanently bail the form stream on non-event-type errors or mid-stream errors", async () => {
    const transientCases: Array<{ label: string; failAttempt1: () => any }> = [
      { label: "bare unknown", failAttempt1: () => failingStream(new Error("unknown session ses_transient")) },
      { label: "invalid session id", failAttempt1: () => Promise.reject(new Error("invalid session id")) },
      { label: "invalid session event", failAttempt1: () => failingStream(new Error("invalid session event: ses_x")) },
      { label: "unknown host event", failAttempt1: () => Promise.reject(new Error("unknown host event")) },
      { label: "invalid event payload", failAttempt1: () => failingStream(new Error("invalid event payload")) },
      {
        label: "unknown event handler",
        failAttempt1: () => Promise.reject(new Error("unknown event handler blew up")),
      },
      {
        label: "cyclic cause transient",
        failAttempt1: () => {
          const cyc: any = new Error("transient cycle")
          cyc.cause = cyc
          return Promise.reject(cyc)
        },
      },
    ]

    for (const tc of transientCases) {
      await withWarnCapture(async () => {
        const handled: any[] = []
        const delivered = createDeferred()
        const ac = new AbortController()
        const { ctx, attempts } = createEventCtx({
          form: ({ attempt, signal }) =>
            attempt === 1
              ? tc.failAttempt1()
              : onceEventStream({ type: "form.replied", data: { id: "f_ok", sessionID: "s1", answer: {} } }, signal),
        })

        try {
          subscribeBridgeEvents(
            ctx,
            {
              disposed: false,
              handleEvent: (evt: any) => {
                handled.push(evt)
                delivered.resolve()
              },
            },
            ac.signal,
            { retryBaseMs: 5, maxRetries: 2, minHealthyMs: 500 },
          )
          await withTimeout(delivered.promise, `form.replied after ${tc.label}`)
          ac.abort()
          assert.equal(attempts.form, 2, `Expected retry for ${tc.label}`)
          assert.equal(handled.length, 1)
        } finally {
          ac.abort()
        }
      })
    }

    // Once a form stream has delivered events, even an "unknown event type" mid-stream error retries instead of bailing permanently.
    await withWarnCapture(async () => {
      const handled: any[] = []
      const secondDelivered = createDeferred()
      const ac = new AbortController()
      const { ctx, attempts } = createEventCtx({
        form: ({ attempt, signal }) =>
          attempt === 1
            ? onceEventStream(
                { type: "form.replied", data: { id: "f_mid_1", sessionID: "s1", answer: {} } },
                signal,
                async () => {
                  throw new Error("unknown event type: form.replied")
                },
              )
            : onceEventStream({ type: "form.replied", data: { id: "f_mid_2", sessionID: "s1", answer: {} } }, signal),
      })

      try {
        subscribeBridgeEvents(
          ctx,
          {
            disposed: false,
            handleEvent: (evt: any) => {
              handled.push(evt)
              if (handled.length >= 2) secondDelivered.resolve()
            },
          },
          ac.signal,
          { retryBaseMs: 5, maxRetries: 2, minHealthyMs: 500 },
        )
        await withTimeout(secondDelivered.promise, "form.replied after mid-stream error")
        ac.abort()
        assert.equal(attempts.form, 2)
        assert.equal(handled.length, 2)
      } finally {
        ac.abort()
      }
    })
  })

  it("permanently bails the form stream before delivery on unsupported/invalid/coded event-type errors", async () => {
    const bailCases: Array<{ label: string; fail: () => any }> = [
      { label: "async unsupported", fail: () => Promise.reject(new Error("unsupported form event type")) },
      {
        label: "sync invalid",
        fail: () => {
          throw new Error("invalid subscription event")
        },
      },
      {
        label: "event type not supported",
        fail: () => failingStream(new Error("event type not supported: form.replied")),
      },
      {
        label: "unrecognized event type",
        fail: () => failingStream(new Error("unrecognized event type: form.cancelled")),
      },
      { label: "UnknownEventType message", fail: () => Promise.reject(new Error("UnknownEventType: form.replied")) },
      {
        label: "UnknownEventTypeError name",
        fail: () => Promise.reject(Object.assign(new Error("rejected"), { name: "UnknownEventTypeError" })),
      },
      {
        label: "UNSUPPORTED_EVENT_TYPE code",
        fail: () => Promise.reject(Object.assign(new Error("rejected"), { code: "UNSUPPORTED_EVENT_TYPE" })),
      },
      {
        label: "event type is not recognized",
        fail: () => failingStream(new Error("event type 'form.replied' is not recognized")),
      },
      {
        label: "event type is not known",
        fail: () => failingStream(new Error("event type form.replied is not known")),
      },
      {
        label: "underscore event_types are not supported",
        fail: () => Promise.reject(new Error("event_types are not supported")),
      },
      {
        label: "EVENT_TYPE_NOT_SUPPORTED code",
        fail: () => Promise.reject(Object.assign(new Error("rejected"), { code: "EVENT_TYPE_NOT_SUPPORTED" })),
      },
      {
        label: "wrapped error/cause chain tag",
        fail: () =>
          Promise.reject(
            Object.assign(new Error("RPC failed"), {
              error: { cause: Object.assign(new Error("rejected"), { _tag: "EventTypeNotSupportedError" }) },
            }),
          ),
      },
    ]

    for (const tc of bailCases) {
      await withWarnCapture(async ({ warnings, waitForWarn }) => {
        const ac = new AbortController()
        let disabledCalls = 0
        const { ctx, attempts } = createEventCtx({ form: () => tc.fail() })
        try {
          subscribeBridgeEvents(
            ctx,
            {
              disposed: false,
              handleEvent: () => {},
              onFormEventStreamDisabled: () => {
                disabledCalls++
              },
            },
            ac.signal,
            { retryBaseMs: 0, maxRetries: 2, minHealthyMs: 500 },
          )
          await waitForWarn(
            (w) => String(w[0] ?? "").includes("event subscription disabled") && w[1]?.stream === "form",
            `form disabled warning (${tc.label})`,
          )
          await flushTurn()
          ac.abort()

          assert.equal(attempts.form, 1, `Expected permanent bail on attempt 1 for ${tc.label}`)
          // Bail must latch the bridge so forms degrade instead of hanging.
          assert.equal(disabledCalls, 1, `Expected onFormEventStreamDisabled for ${tc.label}`)
          assert.equal(warnings.filter((w) => String(w[0] ?? "").includes("event subscription error")).length, 1)
          const disabledWarnings = warnings.filter((w) =>
            String(w[0] ?? "").includes("event subscription disabled"),
          )
          assert.equal(disabledWarnings.length, 1)
          assert.deepEqual(disabledWarnings[0]?.[1], { stream: "form", reason: "unsupported event type" })
          assert.equal(warnings.filter((w) => String(w[0] ?? "").includes("event subscription gave up")).length, 0)
        } finally {
          ac.abort()
        }
      })
    }
  })

  it("warns once when event.subscribe is unavailable and when session retries are exhausted", async () => {
    await withWarnCapture(async ({ warnings }) => {
      const ac = new AbortController()
      let disabledCalls = 0
      try {
        subscribeBridgeEvents(
          {},
          {
            disposed: false,
            handleEvent: () => {},
            onFormEventStreamDisabled: () => {
              disabledCalls++
            },
          },
          ac.signal,
        )
        assert.equal(
          warnings.filter((w) => String(w[0] ?? "").includes("event subscription unavailable")).length,
          1,
        )
        // Missing subscribe must latch forms off, not leave them hanging.
        assert.equal(disabledCalls, 1)
      } finally {
        ac.abort()
      }
    })

    await withWarnCapture(async ({ warnings, waitForWarn }) => {
      const ac = new AbortController()
      const { ctx, attempts } = createEventCtx({
        session: () => failingStream(new Error("host not ready")),
      })
      try {
        subscribeBridgeEvents(
          ctx,
          { disposed: false, handleEvent: () => {} },
          ac.signal,
          { retryBaseMs: 0, maxRetries: 1, minHealthyMs: 1_000 },
        )
        await waitForWarn(
          (w) => String(w[0] ?? "").includes("event subscription gave up"),
          "session stream gave-up warning",
        )
        await flushTurn()
        ac.abort()

        assert.equal(attempts.session, 2)
        assert.equal(
          warnings.filter(
            (w) => String(w[0] ?? "").includes("event subscription error") && w[1]?.stream === "session",
          ).length,
          2,
        )
        const gaveUpWarnings = warnings.filter((w) => String(w[0] ?? "").includes("event subscription gave up"))
        assert.equal(gaveUpWarnings.length, 1)
        assert.deepEqual(gaveUpWarnings[0]?.[1], { stream: "session", retries: 1 })
      } finally {
        ac.abort()
      }
    })
  })

  it("retries host-side AbortError while local signal is live and exits silently on local abort", async () => {
    await withWarnCapture(async ({ warnings }) => {
      const handled: any[] = []
      const delivered = createDeferred()
      const ac = new AbortController()
      const { ctx, attempts } = createEventCtx({
        session: ({ attempt, signal }) =>
          attempt === 1
            ? failingStream(Object.assign(new Error("This operation was aborted"), { name: "AbortError" }))
            : onceEventStream(
                { type: "session.deleted", data: { sessionID: "ses_after_abort" } },
                signal,
                () =>
                  new Promise<IteratorResult<any>>((_, reject) => {
                    const abortErr = () => reject(Object.assign(new Error("aborted"), { name: "AbortError" }))
                    if (signal.aborted) abortErr()
                    else signal.addEventListener("abort", abortErr, { once: true })
                  }),
              ),
      })

      try {
        subscribeBridgeEvents(
          ctx,
          {
            disposed: false,
            handleEvent: (evt: any) => {
              handled.push(evt)
              delivered.resolve()
            },
          },
          ac.signal,
          { retryBaseMs: 5, maxRetries: 2, minHealthyMs: 500 },
        )
        await withTimeout(delivered.promise, "session.deleted after host AbortError")
        ac.abort()
        await flushTurn()

        assert.equal(attempts.session, 2)
        assert.deepEqual(handled, [{ type: "session.deleted", data: { sessionID: "ses_after_abort" } }])
        assert.equal(warnings.length, 1)
      } finally {
        ac.abort()
      }
    })
  })

  it("recovers when event.subscribe rejects, throws synchronously, or returns a non-async-iterable", async () => {
    await withWarnCapture(async ({ warnings }) => {
      const handled: any[] = []
      const delivered = createDeferred()
      const ac = new AbortController()
      const { ctx, attempts } = createEventCtx({
        session: ({ attempt, signal }) => {
          if (attempt === 1) return Promise.reject(new Error("rpc transport down"))
          if (attempt === 2) throw new Error("sync subscribe failure")
          if (attempt === 3) return {} as any
          return onceEventStream({ type: "session.deleted", data: { sessionID: "ses_sub_recovered" } }, signal)
        },
      })

      try {
        subscribeBridgeEvents(
          ctx,
          {
            disposed: false,
            handleEvent: (evt: any) => {
              handled.push(evt)
              delivered.resolve()
            },
          },
          ac.signal,
          { retryBaseMs: 5, maxRetries: 3, minHealthyMs: 500 },
        )
        await withTimeout(delivered.promise, "session.deleted after subscribe failures")
        ac.abort()

        assert.equal(attempts.session, 4)
        assert.deepEqual(handled, [{ type: "session.deleted", data: { sessionID: "ses_sub_recovered" } }])
        assert.equal(warnings.length, 3)
        assert.match(String(warnings[0]?.[1]?.error ?? ""), /rpc transport down/)
        assert.match(String(warnings[1]?.[1]?.error ?? ""), /sync subscribe failure/)
        assert.match(String(warnings[2]?.[1]?.error ?? ""), /did not return an async iterable/)
      } finally {
        ac.abort()
      }
    })
  })

  it("keeps the stream open when bridge.handleEvent throws on a single event", async () => {
    await withWarnCapture(async ({ warnings }) => {
      const handled: string[] = []
      const secondHandled = createDeferred()
      const ac = new AbortController()
      const evts = [
        { type: "session.deleted", data: { sessionID: "ses_bad" } },
        { type: "session.deleted", data: { sessionID: "ses_good" } },
      ]
      const { ctx, attempts } = createEventCtx({
        session: ({ signal }) => {
          let step = 0
          return {
            [Symbol.asyncIterator]: () => ({
              next: async () =>
                step < evts.length ? { value: evts[step++], done: false } : await waitForAbortDone(signal),
            }),
          }
        },
      })

      try {
        subscribeBridgeEvents(
          ctx,
          {
            disposed: false,
            handleEvent: (evt: any) => {
              if (evt?.data?.sessionID === "ses_bad") throw new Error("handler boom")
              handled.push(evt.data.sessionID)
              if (evt?.data?.sessionID === "ses_good") secondHandled.resolve()
            },
          },
          ac.signal,
          { retryBaseMs: 5, maxRetries: 2, minHealthyMs: 500 },
        )
        await withTimeout(secondHandled.promise, "second event delivered after handler error")
        ac.abort()

        assert.equal(attempts.session, 1)
        assert.deepEqual(handled, ["ses_good"])
        const handlerWarnings = warnings.filter((w) => String(w[0] ?? "").includes("event handler error"))
        assert.equal(handlerWarnings.length, 1)
        assert.deepEqual(handlerWarnings[0]?.[1], { stream: "session", error: "handler boom" })
        assert.equal(warnings.filter((w) => String(w[0] ?? "").includes("event subscription error")).length, 0)
      } finally {
        ac.abort()
      }
    })
  })

  it("cancels an active backoff sleep cleanly when aborted mid-backoff", async () => {
    await withWarnCapture(async ({ warnings, waitForWarn }) => {
      const ac = new AbortController()
      const { ctx, attempts } = createEventCtx({
        session: () => failingStream(new Error("transient before backoff")),
      })

      try {
        subscribeBridgeEvents(
          ctx,
          { disposed: false, handleEvent: () => {} },
          ac.signal,
          { retryBaseMs: 60_000, maxRetries: 2, minHealthyMs: 500 },
        )
        await waitForWarn(
          (w) => String(w[0] ?? "").includes("event subscription error") && w[1]?.stream === "session",
          "session error entering backoff",
        )
        ac.abort()
        await flushTurn()

        assert.equal(attempts.session, 1)
        assert.equal(warnings.length, 1)
      } finally {
        ac.abort()
      }
    })
  })
})
