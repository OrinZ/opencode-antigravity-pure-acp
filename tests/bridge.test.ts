import { describe, it } from "node:test"
import assert from "node:assert/strict"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { pathToFileURL } from "node:url"
import {
  Bridge,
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
