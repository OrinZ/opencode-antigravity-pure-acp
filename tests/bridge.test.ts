import { describe, it } from "node:test"
import assert from "node:assert/strict"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { pathToFileURL } from "node:url"
import {
  Bridge,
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
          { disposed: false, handleEvent: (evt: any) => handled.push(evt) },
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
        const { ctx, attempts } = createEventCtx({ form: () => tc.fail() })
        try {
          subscribeBridgeEvents(
            ctx,
            { disposed: false, handleEvent: () => {} },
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
      try {
        subscribeBridgeEvents({}, { disposed: false, handleEvent: () => {} }, ac.signal)
        assert.equal(
          warnings.filter((w) => String(w[0] ?? "").includes("event subscription unavailable")).length,
          1,
        )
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
