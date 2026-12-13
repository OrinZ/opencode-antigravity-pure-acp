import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { fileURLToPath, pathToFileURL } from "node:url"
import {
  ACP_PROVIDER_ID,
  AcpProcess,
  buildModelCatalog,
  discoverCatalog,
  fallbackCatalog,
  isAbortError,
  type AcpContentBlock,
  type AcpDiscoveredModel,
} from "./acp-client.ts"
import {
  extractInterveningMessages,
  findLatestUserTurnIndices,
  formatPriorHistory,
  historyCharBudgetForContextLimit,
  latestUserTurnId,
} from "./history.ts"
import {
  analyzeShellCommand,
  buildPermissionPlan,
  desiredAcpModeForAgent,
  isExpectedPermissionDenial,
  normalizeToolKind,
  type PermissionRule,
} from "./permissions.ts"

const CATALOG_KEY = "antigravity-acp:model-catalog:v2"
const COOLDOWN_KEY = "antigravity-acp:cooldown"
const SESSION_PREFIX = "antigravity-acp:session:"
const CATALOG_TTL_MS = 6 * 60 * 60 * 1000
const DEFAULT_CANCEL_DRAIN_TIMEOUT_MS = 3_000
export const SESSION_EVENT_TYPES = [
  "session.execution.interrupted",
  "session.execution.failed",
  "session.deleted",
] as const
export const FORM_EVENT_TYPES = ["form.replied", "form.cancelled"] as const
const MAX_EMBEDDED_TEXT_BYTES = 256 * 1024
const MAX_LOCAL_IMAGE_BYTES = 10 * 1024 * 1024
const QUOTA_PATTERN = /RESOURCE_EXHAUSTED|Individual quota reached|\(code 429\)|\(code 403\)|PERMISSION_DENIED|API error \(attempt \d+\)/i

export type PendingMediaRef = {
  id: string
  provider?: string
  mediaType?: string
  filename?: string
}

export type BuildPromptBlocksOptions = {
  stageFile?: (bytes: Uint8Array, filename: string | undefined, mediaType: string) => string | undefined
  readLocalFile?: (filePath: string, maxBytes: number) => Uint8Array | undefined
  fileExists?: (filePath: string) => boolean
  mediaRefs?: readonly PendingMediaRef[]
  includeHistory?: boolean
  interveningMessages?: readonly any[]
  maxHistoryChars?: number
}

export type BridgeAcpProcess = {
  readonly isClosed: boolean
  onUpdate?: (params: any) => void
  onServerRequest?: (msg: any) => void
  onAbortRequest?: () => void
  onExit?: (code: number | null, signal: string | null) => void
  initialize: () => Promise<any>
  authenticate: () => Promise<any>
  newSession: (cwd: string) => Promise<any>
  resumeSession: (sessionId: string, cwd: string) => Promise<any>
  setModel: (sessionId: string, modelId: string) => Promise<any>
  setMode: (sessionId: string, modeId: string) => Promise<any>
  setConfigOption: (sessionId: string, configId: string, value: string) => Promise<any>
  prompt: (sessionId: string, prompt: AcpContentBlock[], signal?: AbortSignal) => Promise<any>
  closeSession: (sessionId: string) => Promise<any>
  notify: (method: string, params: any) => void
  replyResult: (id: string | number, result: any) => void
  replyError: (id: string | number, code: number, message: string) => void
  setActiveSession: (sessionId: string | undefined) => void
  waitForIdle: (timeoutMs?: number) => Promise<boolean>
  dispose: () => Promise<void>
}

export type BridgeOptions = {
  cancelDrainTimeoutMs?: number
  createProcess?: (cwd: string) => BridgeAcpProcess
  stageRootDir?: string
}

type SessionState = {
  sessionID: string
  cwd: string
  proc?: BridgeAcpProcess
  acpSessionId?: string
  activeModelId?: string
  lastModelId?: string
  lastVariant?: string
  lastModeId?: string
  lastContextUsed?: number
  activeTurn?: TurnState
  turnEpoch: number
  setupTail: Promise<void>
  stagedDir?: string
  stagedSeq: number
  pendingMediaRefs?: PendingMediaRef[]
  pendingContextMessages?: readonly any[]
  needsHistorySeed?: boolean
  lastSyncedUserId?: string
}

type TurnState = {
  controller?: ReadableStreamDefaultController<any>
  seq: number
  openTextId?: string
  openReasoningId?: string
  contextUsed?: number
  activeTools: Map<string, { name: string; lastOutput?: string }>
  permissionCancels: Set<() => void>
  finished: boolean
  abortedOnQuota: boolean
  abortController: AbortController
  done: Promise<void>
  resolveDone: () => void
}

type CatalogChange = () => void

function acpMeta() {
  return { providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } } }
}

export function readHeader(headers: any, name: string): string | undefined {
  if (!headers) return undefined
  if (typeof headers.get === "function") {
    const val = headers.get(name)
    return typeof val === "string" && val.length > 0 ? val : undefined
  }
  const lower = name.toLowerCase()
  const direct = headers[name] ?? headers[lower]
  if (typeof direct === "string" && direct.length > 0) return direct
  if (typeof headers === "object") {
    for (const [key, val] of Object.entries(headers)) {
      if (key.toLowerCase() === lower && typeof val === "string" && val.length > 0) {
        return val
      }
    }
  }
  return undefined
}

function asNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined
}

export function buildUsage(raw: any, contextUsed?: number): any {
  const num = asNumber
  const rawInput = num(raw?.inputTokens) ?? num(raw?.input_tokens)
  const output = num(raw?.outputTokens) ?? num(raw?.output_tokens)
  const rawTotal = num(raw?.totalTokens) ?? num(raw?.total_tokens)
  const rawCacheRead = num(raw?.cachedReadTokens) ?? num(raw?.cached_read_tokens)
  const rawCacheWrite = num(raw?.cachedWriteTokens) ?? num(raw?.cached_write_tokens)
  const reasoning = num(raw?.thoughtTokens) ?? num(raw?.thought_tokens)
  const cacheSum = (rawCacheRead ?? 0) + (rawCacheWrite ?? 0)
  const derivedInput = rawTotal !== undefined && output !== undefined ? Math.max(0, rawTotal - output) : undefined

  let rawInputTotal: number | undefined
  if (rawInput !== undefined) {
    if (cacheSum > 0 && derivedInput !== undefined) {
      const exclusiveErr = Math.abs(rawInput + cacheSum - derivedInput)
      const inclusiveErr = Math.abs(rawInput - derivedInput)
      rawInputTotal = exclusiveErr < inclusiveErr ? rawInput + cacheSum : rawInput
    } else {
      rawInputTotal = rawInput
    }
  } else {
    rawInputTotal = derivedInput
  }

  const validContextUsed =
    contextUsed !== undefined && Number.isFinite(contextUsed) && contextUsed > 0 ? contextUsed : undefined
  const effectiveOutput = Math.max(output ?? 0, reasoning ?? 0)
  const inputTotal = validContextUsed !== undefined ? Math.max(0, validContextUsed - effectiveOutput) : rawInputTotal

  let cr: number | undefined
  let cw: number | undefined
  if (
    validContextUsed !== undefined &&
    inputTotal !== undefined &&
    rawInputTotal !== undefined &&
    rawInputTotal > 0 &&
    inputTotal < rawInputTotal
  ) {
    const scale = inputTotal / rawInputTotal
    cr = rawCacheRead !== undefined ? Math.min(inputTotal, Math.round(rawCacheRead * scale)) : undefined
    cw =
      rawCacheWrite !== undefined
        ? Math.min(Math.max(0, inputTotal - (cr ?? 0)), Math.round(rawCacheWrite * scale))
        : undefined
  } else {
    cr = rawCacheRead !== undefined ? Math.min(rawCacheRead, inputTotal ?? rawCacheRead) : undefined
    cw = rawCacheWrite !== undefined ? Math.min(rawCacheWrite, Math.max(0, (inputTotal ?? rawCacheWrite) - (cr ?? 0))) : undefined
  }

  const noCache = inputTotal !== undefined ? Math.max(0, inputTotal - (cr ?? 0) - (cw ?? 0)) : undefined
  const text = output !== undefined ? Math.max(0, output - (reasoning ?? 0)) : undefined
  return {
    inputTokens: { total: inputTotal, noCache, cacheRead: cr, cacheWrite: cw },
    outputTokens: { total: output, text, reasoning },
  }
}

export function finishReasonFor(raw: string | undefined): any {
  switch (raw) {
    case "max_tokens":
      return { unified: "length", raw: raw ?? "max_tokens" }
    case "refusal":
      return { unified: "content-filter", raw: raw ?? "refusal" }
    case "cancelled":
      return { unified: "stop", raw: raw ?? "cancelled" }
    case "error":
      return { unified: "error", raw: raw ?? "error" }
    default:
      return { unified: "stop", raw: raw ?? "end_turn" }
  }
}

const TEXT_APPLICATION_MIMES = new Set([
  "application/json",
  "application/xml",
  "application/javascript",
  "application/typescript",
  "application/x-javascript",
  "application/x-typescript",
  "application/yaml",
  "application/x-yaml",
  "application/toml",
  "application/sql",
  "application/graphql",
  "application/x-sh",
  "application/ecmascript",
])

const MIME_EXTENSIONS: Record<string, string> = {
  "application/pdf": ".pdf",
  "text/plain": ".txt",
  "text/markdown": ".md",
  "text/csv": ".csv",
  "text/html": ".html",
  "application/json": ".json",
  "application/xml": ".xml",
  "image/png": ".png",
  "image/jpeg": ".jpg",
  "image/webp": ".webp",
  "image/gif": ".gif",
}

export function isTextMimeType(mediaType: string): boolean {
  const mime = mediaType.split(";")[0]?.trim().toLowerCase() ?? ""
  if (!mime) return false
  if (mime.startsWith("text/")) return true
  if (TEXT_APPLICATION_MIMES.has(mime)) return true
  return mime.startsWith("application/") && (mime.endsWith("+json") || mime.endsWith("+xml"))
}

export function extractUrlString(data: any): string | undefined {
  if (data instanceof URL) {
    return data.protocol === "data:" ? undefined : data.href
  }
  if (typeof data !== "string") return undefined
  const trimmed = data.trim()
  return /^(?:file|https?):\/\//i.test(trimmed) ? trimmed : undefined
}

export function resolveLocalFilePath(value: string): string | undefined {
  const trimmed = value.trim()
  if (!trimmed) return undefined
  if (/^file:\/\//i.test(trimmed)) {
    try {
      return fileURLToPath(trimmed)
    } catch {
      return undefined
    }
  }
  return path.isAbsolute(trimmed) ? trimmed : undefined
}

function extensionForMime(mediaType: string): string {
  const mime = mediaType.split(";")[0]?.trim().toLowerCase() ?? ""
  return MIME_EXTENSIONS[mime] ?? ".bin"
}

function sanitizeFilename(name: string | undefined, mediaType: string): string {
  const rawBase = name ? path.win32.basename(name.trim()) : ""
  const cleaned = rawBase.replace(/[^a-zA-Z0-9._-]/g, "_")
  const safeBase = !cleaned || /^\.+$/.test(cleaned) ? "attachment" : cleaned
  if (path.extname(safeBase)) return safeBase
  return `${safeBase}${extensionForMime(mediaType)}`
}

function defaultFileExists(filePath: string): boolean {
  try {
    return fs.statSync(filePath).isFile()
  } catch {
    return false
  }
}

function defaultReadLocalFile(filePath: string, maxBytes: number): Uint8Array | undefined {
  try {
    const st = fs.statSync(filePath)
    if (!st.isFile() || st.size <= 0 || st.size > maxBytes) return undefined
    return fs.readFileSync(filePath)
  } catch {
    return undefined
  }
}

function formatMediaRefFallback(ref: PendingMediaRef): string {
  const label = ref.filename || ref.id || "attachment"
  const metaParts: string[] = []
  if (ref.mediaType) metaParts.push(ref.mediaType)
  if (ref.provider) metaParts.push(`provider: ${ref.provider}`)
  if (ref.filename && ref.id && ref.filename !== ref.id) metaParts.push(`ref: ${ref.id}`)
  const suffix = metaParts.length > 0 ? ` (${metaParts.join(", ")})` : ""
  return `[Attached media reference: ${label}${suffix}]`
}

function isResolvableMediaRefId(id: string): boolean {
  const trimmed = id.trim()
  if (!trimmed) return false
  return /^(?:file|https?):\/\//i.test(trimmed) || path.isAbsolute(trimmed)
}

/**
 * Strip outer-harness compaction/effort markers and resolve or translate OpenCode
 * media ref parts before the AI SDK adapter rejects them.
 */
export function sanitizeContextMessages(messages: any): {
  messages: any
  latestUserMediaRefs: PendingMediaRef[]
} {
  if (!Array.isArray(messages)) return { messages, latestUserMediaRefs: [] }
  const latestUserIndices = new Set(findLatestUserTurnIndices(messages))

  const latestUserMediaRefs: PendingMediaRef[] = []
  const sanitized = messages.map((msg: any, msgIndex: number) => {
    if (!msg || !Array.isArray(msg.content)) return msg
    let changed = false
    const content: any[] = []
    for (const part of msg.content) {
      if (!part || typeof part !== "object") {
        content.push(part)
        continue
      }
      if (part.type === "compaction" || part.type === "effort") {
        changed = true
        continue
      }
      if (part.type === "media" && part.media?.source?.type === "ref") {
        changed = true
        const ref: PendingMediaRef = {
          id: String(part.media.source.id ?? "").trim(),
          ...(typeof part.media.source.provider === "string" && part.media.source.provider.trim()
            ? { provider: part.media.source.provider.trim() }
            : {}),
          ...((typeof part.media.mediaType === "string" && part.media.mediaType.trim()) ||
          (typeof part.media.source.mediaType === "string" && part.media.source.mediaType.trim())
            ? {
                mediaType: String(part.media.mediaType ?? part.media.source.mediaType ?? "").trim(),
              }
            : {}),
          ...(typeof part.filename === "string" && part.filename.trim()
            ? { filename: part.filename.trim() }
            : {}),
        }
        if (latestUserIndices.has(msgIndex) && isResolvableMediaRefId(ref.id)) {
          latestUserMediaRefs.push(ref)
        } else {
          content.push({ type: "text", text: formatMediaRefFallback(ref) })
        }
        continue
      }
      content.push(part)
    }

    if (!changed) return msg
    if (content.length === 0 && msg.role === "assistant") {
      return { ...msg, content: [{ type: "text", text: "[Prior assistant step]" }] }
    }
    return { ...msg, content }
  })

  return { messages: sanitized, latestUserMediaRefs }
}

export function fileDataToBase64(data: any): string | undefined {
  if (data instanceof Uint8Array) return Buffer.from(data).toString("base64")
  if (data instanceof URL) {
    if (data.protocol !== "data:") return undefined
    data = data.href
  }
  if (typeof data !== "string") return undefined
  if (/^data:/i.test(data)) {
    const match = /^data:[^;,]+(?:;[^,]*)*;base64,(.*)$/is.exec(data)
    return match?.[1] || undefined
  }
  if (data.includes("://") || data.includes("\\") || /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(data)) return undefined
  if (data.length < 32 && data.startsWith("/") && !data.startsWith("/9j/")) return undefined
  if (data.length < 4 || data.length % 4 !== 0) return undefined
  return /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(data) ? data : undefined
}

function inferDataUrlMime(data: any): string {
  const str = data instanceof URL ? data.href : typeof data === "string" ? data : ""
  if (!/^data:/i.test(str)) return ""
  const match = /^data:([^;,]+)(?:;[^,]*)*;base64,/is.exec(str)
  return match?.[1]?.trim().toLowerCase() ?? ""
}

function detectPairedLocalPath(blocks: AcpContentBlock[], fileExists: (filePath: string) => boolean): string | undefined {
  const prev = blocks[blocks.length - 1]
  if (!prev || prev.type !== "text") return undefined
  const match = /^Attached file:\s*(.+)$/.exec(prev.text)
  const candidate = match?.[1]?.trim()
  if (!candidate || !path.isAbsolute(candidate)) return undefined
  return fileExists(candidate) ? candidate : undefined
}

function makeResourceLink(uri: string, name: string, mediaType: string): AcpContentBlock {
  return {
    type: "resource_link",
    uri,
    name,
    ...(mediaType ? { mimeType: mediaType } : {}),
  }
}

function fileAttachmentFallback(filename: string | undefined, mediaType: string): AcpContentBlock {
  return { type: "text", text: `[Attached file: ${filename ?? (mediaType || "file")}]` }
}

function pushLocalOrUrlBlock(
  blocks: AcpContentBlock[],
  target: string,
  filename: string | undefined,
  mediaType: string,
  readLocalFile: (filePath: string, maxBytes: number) => Uint8Array | undefined,
): boolean {
  const localPath = resolveLocalFilePath(target)
  if (localPath) {
    if (mediaType.startsWith("image/")) {
      const bytes = readLocalFile(localPath, MAX_LOCAL_IMAGE_BYTES)
      if (bytes) {
        blocks.push({ type: "image", data: Buffer.from(bytes).toString("base64"), mimeType: mediaType })
        return true
      }
    }
    const uri = /^file:\/\//i.test(target) ? target : pathToFileURL(localPath).href
    blocks.push(makeResourceLink(uri, filename ?? path.win32.basename(localPath), mediaType))
    return true
  }
  if (/^https?:\/\//i.test(target)) {
    blocks.push(makeResourceLink(target, filename ?? target, mediaType))
    return true
  }
  return false
}

function pushStagedOrFallback(
  blocks: AcpContentBlock[],
  bytes: Uint8Array,
  filename: string | undefined,
  mediaType: string,
  options: BuildPromptBlocksOptions | undefined,
): void {
  const stagedPath = options?.stageFile?.(bytes, filename, mediaType)
  if (stagedPath) {
    blocks.push(
      makeResourceLink(
        pathToFileURL(stagedPath).href,
        filename ?? path.win32.basename(stagedPath),
        mediaType,
      ),
    )
    return
  }
  blocks.push(fileAttachmentFallback(filename, mediaType))
}

function pushFilePartBlock(
  blocks: AcpContentBlock[],
  part: any,
  options: BuildPromptBlocksOptions | undefined,
  fileExists: (filePath: string) => boolean,
  readLocalFile: (filePath: string, maxBytes: number) => Uint8Array | undefined,
): void {
  const rawMedia = String(part.mediaType ?? "").split(";")[0]?.trim().toLowerCase() ?? ""
  const media = rawMedia || inferDataUrlMime(part.data)
  const filename = typeof part.filename === "string" && part.filename.trim() ? part.filename.trim() : undefined
  const pairedLocalPath = detectPairedLocalPath(blocks, fileExists)
  const b64 = fileDataToBase64(part.data)

  if (media.startsWith("image/") && b64) {
    blocks.push({ type: "image", data: b64, mimeType: media })
    return
  }

  if (b64) {
    const bytes = part.data instanceof Uint8Array ? part.data : Buffer.from(b64, "base64")
    if (isTextMimeType(media)) {
      if (bytes.byteLength <= MAX_EMBEDDED_TEXT_BYTES || (!pairedLocalPath && !options?.stageFile)) {
        if (pairedLocalPath) blocks.pop()
        const uri = pairedLocalPath
          ? pathToFileURL(pairedLocalPath).href
          : `attachment:///${encodeURIComponent(sanitizeFilename(filename, media))}`
        const textBytes =
          bytes.byteLength > MAX_EMBEDDED_TEXT_BYTES ? bytes.subarray(0, MAX_EMBEDDED_TEXT_BYTES) : bytes
        blocks.push({
          type: "resource",
          resource: { uri, mimeType: media, text: Buffer.from(textBytes).toString("utf8") },
        })
        return
      }
    }
    if (pairedLocalPath) {
      blocks.pop()
      blocks.push(
        makeResourceLink(
          pathToFileURL(pairedLocalPath).href,
          filename ?? path.win32.basename(pairedLocalPath),
          media,
        ),
      )
      return
    }
    pushStagedOrFallback(blocks, bytes, filename, media, options)
    return
  }

  const url = extractUrlString(part.data)
  if (url && pushLocalOrUrlBlock(blocks, url, filename, media, readLocalFile)) return
  blocks.push(fileAttachmentFallback(filename, media))
}

function pushMediaRefBlock(
  blocks: AcpContentBlock[],
  ref: PendingMediaRef,
  readLocalFile: (filePath: string, maxBytes: number) => Uint8Array | undefined,
): void {
  const mediaType = ref.mediaType?.split(";")[0]?.trim().toLowerCase() ?? ""
  if (pushLocalOrUrlBlock(blocks, ref.id, ref.filename, mediaType, readLocalFile)) return
  blocks.push({ type: "text", text: formatMediaRefFallback(ref) })
}

function prependTextBlock(blocks: AcpContentBlock[], prefix: string | undefined): void {
  if (!prefix) return
  if (blocks[0]?.type === "text") {
    blocks[0] = { type: "text", text: `${prefix}\n\n${blocks[0].text}` }
  } else {
    blocks.unshift({ type: "text", text: prefix })
  }
}

export function buildPromptBlocks(prompt: any, options?: BuildPromptBlocksOptions): AcpContentBlock[] {
  const fileExists = options?.fileExists ?? defaultFileExists
  const readLocalFile = options?.readLocalFile ?? defaultReadLocalFile
  const messages: any[] = Array.isArray(prompt) ? prompt : []
  const userIndices = findLatestUserTurnIndices(messages)
  const blocks: AcpContentBlock[] = []

  for (const idx of userIndices) {
    const user = messages[idx]
    const msgBlocks: AcpContentBlock[] = []
    if (typeof user?.content === "string") {
      if (user.content.length > 0) msgBlocks.push({ type: "text", text: user.content })
    } else if (Array.isArray(user?.content)) {
      for (const part of user.content) {
        if (!part || typeof part !== "object") continue
        if (part.type === "text" && typeof part.text === "string" && part.text.length > 0) {
          msgBlocks.push({ type: "text", text: part.text })
        } else if (part.type === "file") {
          pushFilePartBlock(msgBlocks, part, options, fileExists, readLocalFile)
        }
      }
    }
    if (msgBlocks.length === 0) continue
    const prevBlock = blocks[blocks.length - 1]
    const firstMsgBlock = msgBlocks[0]
    if (prevBlock?.type === "text" && firstMsgBlock?.type === "text") {
      prevBlock.text = `${prevBlock.text}\n\n${firstMsgBlock.text}`
      blocks.push(...msgBlocks.slice(1))
    } else {
      blocks.push(...msgBlocks)
    }
  }

  if (options?.mediaRefs) {
    for (const ref of options.mediaRefs) {
      pushMediaRefBlock(blocks, ref, readLocalFile)
    }
  }
  if (blocks.length === 0) blocks.push({ type: "text", text: "Continue." })

  const historyPrefix = options?.includeHistory
    ? formatPriorHistory(
        userIndices.length > 0 ? messages.slice(0, userIndices[0]) : messages,
        options.maxHistoryChars !== undefined ? { maxChars: options.maxHistoryChars } : undefined,
      )
    : options?.interveningMessages && options.interveningMessages.length > 0
      ? formatPriorHistory(options.interveningMessages, {
          mode: "intervening",
          ...(options.maxHistoryChars !== undefined ? { maxChars: options.maxHistoryChars } : {}),
        })
      : undefined
  prependTextBlock(blocks, historyPrefix)
  return blocks
}

function formatContentBlock(block: any): string {
  if (typeof block === "string") return block
  if (!block || typeof block !== "object") return ""
  if (block.type === "text" && typeof block.text === "string") return block.text
  if (block.type === "resource" && block.resource && typeof block.resource === "object") {
    if (typeof block.resource.text === "string") return block.resource.text
    if (typeof block.resource.uri === "string") return `[resource: ${block.resource.uri}]`
  }
  if (block.type === "resource_link") {
    const label = block.name ?? block.uri
    return label ? `[resource: ${String(label)}]` : "[resource_link]"
  }
  return `[${String(block.type ?? "content")}]`
}

function formatToolContentPart(part: any): string {
  if (!part || typeof part !== "object") return ""
  if (part.type === "text") return String(part.text ?? "")
  if (part.type === "content") return formatContentBlock(part.content)
  if (part.type === "diff") return `Updated ${String(part.path || "file")}`
  if (part.type === "terminal") return `[terminal: ${String(part.terminalId ?? "output")}]`
  return `[${String(part.type ?? "file")}]`
}

export function extractToolContentText(update: any): string | undefined {
  const content = update?.content
  if (!Array.isArray(content)) return undefined
  const text = content
    .map(formatToolContentPart)
    .filter((s) => s.length > 0)
    .join("\n")
  return text.length > 0 ? text : undefined
}

export function toolResultText(update: any, fallbackText?: string): any {
  const extracted = extractToolContentText(update)
  if (extracted) return extracted
  if (fallbackText) return fallbackText
  if (update?.rawOutput !== undefined) {
    if (typeof update.rawOutput === "string") return update.rawOutput
    const status = String(update?.status ?? "completed")
    if (status !== "completed" && typeof update.rawOutput === "object" && update.rawOutput !== null) {
      const errMsg = update.rawOutput.error ?? update.rawOutput.message
      if (typeof errMsg === "string" && errMsg.length > 0) return errMsg
    }
    try {
      return JSON.parse(JSON.stringify(update.rawOutput))
    } catch {
      return String(update.rawOutput)
    }
  }
  return { status: String(update?.status ?? "completed") }
}

export function resolveModelTarget(
  model: AcpDiscoveredModel,
  variant?: string,
): { acpModelId: string; thoughtLevel?: string } {
  const chosen =
    (variant ? model.variants.find((v) => v.id === variant) : undefined) ??
    model.variants.find((v) => v.acpModelId === model.defaultAcpModelId) ??
    model.variants.find((v) => v.id === "high") ??
    model.variants[0]
  const acpModelId = chosen?.acpModelId ?? model.defaultAcpModelId
  const thoughtLevel = chosen?.id && chosen.id.toLowerCase() !== "default" ? chosen.id : undefined
  return { acpModelId, thoughtLevel }
}

function stripPendingContextPayloads(messages: readonly any[]): any[] {
  return messages.map((msg) => {
    if (!msg || typeof msg !== "object" || !Array.isArray(msg.content)) return msg
    let changed = false
    const content = msg.content.map((part: any) => {
      if (!part || typeof part !== "object") return part
      if (part.type === "file" && "data" in part) {
        changed = true
        return { type: "file", filename: part.filename, mediaType: part.mediaType }
      }
      if (part.type === "media" && part.media && typeof part.media === "object") {
        changed = true
        return {
          type: "media",
          filename: part.filename,
          mediaType: part.mediaType ?? part.media.mediaType,
        }
      }
      return part
    })
    return changed ? { ...msg, content } : msg
  })
}

export class Bridge {
  catalog: AcpDiscoveredModel[] = fallbackCatalog()
  disposed = false
  fallbackCwd: string
  ctx: any
  onCatalogChanged: CatalogChange
  sessions = new Map<string, SessionState>()
  private readonly cancelDrainTimeoutMs: number
  private readonly createProcess: (cwd: string) => BridgeAcpProcess
  private readonly stageRootDir: string

  constructor(ctx: any, fallbackCwd: string, onCatalogChanged: CatalogChange, options: BridgeOptions = {}) {
    this.ctx = ctx
    this.fallbackCwd = fallbackCwd
    this.onCatalogChanged = onCatalogChanged
    this.cancelDrainTimeoutMs = options.cancelDrainTimeoutMs ?? DEFAULT_CANCEL_DRAIN_TIMEOUT_MS
    this.createProcess = options.createProcess ?? ((cwd) => new AcpProcess({ cwd }))
    this.stageRootDir = options.stageRootDir ?? path.join(os.tmpdir(), "opencode-antigravity-acp")
  }

  async loadCatalog(): Promise<boolean> {
    try {
      const cached = await this.ctx.storage.get(CATALOG_KEY)
      if (cached && Array.isArray(cached.models) && cached.models.length > 0) {
        let strippedDefault = false
        this.catalog = cached.models.map((m: any) => {
          const rawVariants = Array.isArray(m?.variants) ? m.variants : []
          const variants = rawVariants.filter((v: any) => String(v?.id ?? "").toLowerCase() !== "default")
          if (variants.length !== rawVariants.length) strippedDefault = true
          return { ...m, variants }
        })
        if (strippedDefault) {
          const updatedAt = typeof cached.updatedAt === "number" ? cached.updatedAt : Date.now()
          void Promise.resolve(
            this.ctx?.storage?.set?.(CATALOG_KEY, { version: 2, updatedAt, models: this.catalog }),
          ).catch(() => undefined)
        }
        const hasAllLimits = this.catalog.every(
          (m: any) => typeof m?.contextLimit === "number" && Number.isFinite(m.contextLimit) && m.contextLimit > 0,
        )
        if (!hasAllLimits) return true
        return typeof cached.updatedAt === "number" && Date.now() - cached.updatedAt > CATALOG_TTL_MS
      }
    } catch {}
    return true
  }

  async refreshCatalog(): Promise<void> {
    if (this.disposed) return
    try {
      const discovered = await discoverCatalog(this.fallbackCwd)
      if (discovered.length === 0) return
      this.catalog = discovered
      try {
        await this.ctx.storage.set(CATALOG_KEY, { version: 2, updatedAt: Date.now(), models: discovered })
      } catch {}
      this.onCatalogChanged()
    } catch {}
  }

  recordModelContextLimit(modelID: string | undefined, size: number): boolean {
    if (!modelID || !Number.isFinite(size) || size <= 0) return false
    const entry = this.catalog.find((m) => m.id === modelID)
    if (!entry || entry.contextLimit === size) return false
    entry.contextLimit = size
    void Promise.resolve(
      this.ctx?.storage?.set?.(CATALOG_KEY, { version: 2, updatedAt: Date.now(), models: this.catalog }),
    ).catch(() => undefined)
    this.onCatalogChanged()
    return true
  }

  getOrCreate(sessionID: string): SessionState {
    let s = this.sessions.get(sessionID)
    if (!s) {
      s = {
        sessionID,
        cwd: this.fallbackCwd,
        turnEpoch: 0,
        setupTail: Promise.resolve(),
        stagedSeq: 0,
      }
      this.sessions.set(sessionID, s)
    }
    return s
  }

  recordPendingContext(sessionID: string, messages: readonly any[], refs: PendingMediaRef[]): void {
    if (!sessionID) return
    const existing = this.sessions.get(sessionID)
    if (!existing && refs.length === 0 && messages.length === 0) return
    const s = existing ?? this.getOrCreate(sessionID)
    s.pendingContextMessages = messages.length > 0 ? stripPendingContextPayloads(messages) : undefined
    s.pendingMediaRefs = refs.length > 0 ? refs : undefined
  }

  private stageAttachment(
    s: SessionState,
    bytes: Uint8Array,
    filename: string | undefined,
    mediaType: string,
  ): string | undefined {
    try {
      if (!s.stagedDir) {
        fs.mkdirSync(this.stageRootDir, { recursive: true })
        const safeSession = s.sessionID.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 32) || "session"
        s.stagedDir = fs.mkdtempSync(path.join(this.stageRootDir, `${safeSession}-`))
      }
      const targetName = `${++s.stagedSeq}-${sanitizeFilename(filename, mediaType)}`
      const targetPath = path.join(s.stagedDir, targetName)
      fs.writeFileSync(targetPath, bytes)
      return targetPath
    } catch {
      return undefined
    }
  }

  async resolveCwd(sessionID: string, headers: any): Promise<string> {
    try {
      const info = await this.ctx.session.get({ sessionID: sessionID as any })
      const dir = info?.location?.directory ?? info?.directory
      if (typeof dir === "string" && dir.length > 0) return dir
    } catch {}
    const header = readHeader(headers, "x-opencode-workspace")
    if (header) return header
    return this.fallbackCwd
  }

  private async readStoredSession(
    sessionID: string,
  ): Promise<{ sessionId: string; lastSyncedUserId?: string; seeded: boolean } | undefined> {
    try {
      const value = await this.ctx.storage.get(`${SESSION_PREFIX}${sessionID}`)
      if (typeof value === "string" && value) return { sessionId: value, seeded: true }
      if (value && typeof value === "object" && typeof value.sessionId === "string" && value.sessionId) {
        return {
          sessionId: value.sessionId,
          ...(typeof value.lastSyncedUserId === "string" && value.lastSyncedUserId
            ? { lastSyncedUserId: value.lastSyncedUserId }
            : {}),
          seeded: value.seeded !== false,
        }
      }
      return undefined
    } catch {
      return undefined
    }
  }

  private async storeSession(
    sessionID: string,
    acpSessionId: string,
    lastSyncedUserId?: string,
    seeded = true,
  ): Promise<void> {
    if (!acpSessionId) return
    try {
      await this.ctx.storage.set(`${SESSION_PREFIX}${sessionID}`, {
        sessionId: acpSessionId,
        ...(lastSyncedUserId ? { lastSyncedUserId } : {}),
        ...(!seeded ? { seeded: false } : {}),
      })
    } catch {}
  }

  private async clearStoredSessionId(sessionID: string): Promise<void> {
    try {
      await this.ctx.storage.remove(`${SESSION_PREFIX}${sessionID}`)
    } catch {}
  }

  private async readCooldown(): Promise<number> {
    try {
      const rec = await this.ctx.storage.get(COOLDOWN_KEY)
      return typeof rec?.until === "number" ? rec.until : 0
    } catch {
      return 0
    }
  }

  private async tripCooldown(reason: string): Promise<void> {
    try {
      await this.ctx.storage.set(COOLDOWN_KEY, { until: Date.now() + 60_000, reason })
    } catch {}
  }

  hasSession(sessionID: string): boolean {
    return this.sessions.has(sessionID)
  }

  private emit(turn: TurnState, part: any): void {
    if (!turn.controller) return
    if (turn.finished && part?.type !== "finish") return
    try {
      turn.controller.enqueue(part)
    } catch {}
  }

  private emitImmediate(sessionID: string, text: string, rawFinish: string): any {
    const id = "t_local"
    return {
      stream: new ReadableStream<any>({
        start: (controller) => {
          const meta = { providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } }
          controller.enqueue({ type: "stream-start", warnings: [] })
          controller.enqueue({ type: "text-start", id, ...meta })
          controller.enqueue({ type: "text-delta", id, delta: text })
          controller.enqueue({ type: "text-end", id, ...meta })
          controller.enqueue({
            type: "finish",
            finishReason: finishReasonFor(rawFinish),
            usage: buildUsage(undefined),
            ...meta,
          })
          controller.close()
        },
      }),
    }
  }

  private closeOpenBlocks(turn: TurnState): void {
    const meta = acpMeta()
    if (turn.openReasoningId) {
      this.emit(turn, { type: "reasoning-end", id: turn.openReasoningId, ...meta })
      turn.openReasoningId = undefined
    }
    if (turn.openTextId) {
      this.emit(turn, { type: "text-end", id: turn.openTextId, ...meta })
      turn.openTextId = undefined
    }
  }

  private handleUpdate(s: SessionState, turn: TurnState, params: any): void {
    if (s.activeTurn !== turn) return
    const update = params?.update ?? params ?? {}
    const kind = String(update.sessionUpdate ?? update.session_update ?? "")

    if (kind === "usage_update") {
      const used = asNumber(update.used)
      if (used !== undefined && used > 0) turn.contextUsed = used
      const size = asNumber(update.size)
      if (size !== undefined && size > 0) this.recordModelContextLimit(s.activeModelId, size)
      return
    }
    if (kind === "session_info_update" && typeof update.title === "string" && update.title.trim()) {
      void this.ctx.session
        .update({ sessionID: s.sessionID as any, title: update.title.trim() })
        .catch(() => undefined)
      return
    }
    if (kind === "current_mode_update") {
      const modeId = update.currentModeId ?? update.modeId
      if (typeof modeId === "string" && modeId) s.lastModeId = modeId
      return
    }
    if (kind === "config_option_update") {
      if (Array.isArray(update.configOptions)) {
        const modeOpt = update.configOptions.find((opt: any) => (opt?.id ?? opt?.configId) === "mode")
        const modeId = modeOpt?.currentValue ?? modeOpt?.value
        if (typeof modeId === "string" && modeId) s.lastModeId = modeId
      } else if ((update.configId ?? update.id) === "mode") {
        const modeId = update.currentValue ?? update.value
        if (typeof modeId === "string" && modeId) s.lastModeId = modeId
      }
      return
    }
    if (turn.finished) return

    if (kind === "agent_thought_chunk") {
      const text = update?.content?.text
      if (typeof text !== "string" || text.length === 0) return
      if (turn.openTextId) {
        const id = turn.openTextId
        turn.openTextId = undefined
        this.emit(turn, { type: "text-end", id, ...acpMeta() })
      }
      if (!turn.openReasoningId) {
        turn.openReasoningId = `r_${++turn.seq}`
        this.emit(turn, { type: "reasoning-start", id: turn.openReasoningId, ...acpMeta() })
      }
      this.emit(turn, { type: "reasoning-delta", id: turn.openReasoningId, delta: text })
      return
    }

    if (kind === "agent_message_chunk") {
      const text = update?.content?.text
      if (typeof text !== "string" || text.length === 0) return
      if (QUOTA_PATTERN.test(text)) {
        turn.abortedOnQuota = true
        void this.tripCooldown(text.slice(0, 300))
        if (s.acpSessionId) s.proc?.notify("session/cancel", { sessionId: s.acpSessionId })
        this.finalizeTurn(s, turn, { stopReason: "quota", usage: undefined }, text)
        return
      }
      if (turn.openReasoningId) {
        const id = turn.openReasoningId
        turn.openReasoningId = undefined
        this.emit(turn, { type: "reasoning-end", id, ...acpMeta() })
      }
      if (!turn.openTextId) {
        turn.openTextId = `t_${++turn.seq}`
        this.emit(turn, { type: "text-start", id: turn.openTextId, ...acpMeta() })
      }
      this.emit(turn, { type: "text-delta", id: turn.openTextId, delta: text })
      return
    }

    if (kind === "tool_call" || kind === "tool_call_update") {
      const callId = String(update.toolCallId ?? "")
      if (!callId) return
      let entry = turn.activeTools.get(callId)
      if (!entry) {
        if (kind !== "tool_call") return
        const rawName = String(update.name ?? update.kind ?? "tool")
        const name = `acp_${rawName}`
        entry = { name }
        turn.activeTools.set(callId, entry)
        this.closeOpenBlocks(turn)
        const input = JSON.stringify(update.rawInput ?? update.args ?? {})
        this.emit(turn, {
          type: "tool-input-start",
          id: callId,
          toolName: name,
          providerExecuted: true,
          ...acpMeta(),
        })
        this.emit(turn, { type: "tool-input-delta", id: callId, delta: input })
        this.emit(turn, { type: "tool-input-end", id: callId, ...acpMeta() })
        this.emit(turn, {
          type: "tool-call",
          toolCallId: callId,
          toolName: name,
          input,
          providerExecuted: true,
          ...acpMeta(),
        })
      }
      const chunkText = extractToolContentText(update)
      if (chunkText) entry.lastOutput = chunkText
      const status = String(update.status ?? "")
      if (["completed", "failed", "error", "cancelled"].includes(status)) {
        turn.activeTools.delete(callId)
        this.emit(turn, {
          type: "tool-result",
          toolCallId: callId,
          toolName: entry.name,
          result: toolResultText(update, entry.lastOutput),
          isError: status !== "completed",
          ...acpMeta(),
        })
      }
    }
  }

  private async readLivePermissionRules(sessionID: string, agent: string): Promise<PermissionRule[] | undefined> {
    try {
      const agentRes = await this.ctx?.agent?.get?.({ agentID: agent as any })
      const agentInfo = agentRes?.data ?? agentRes
      if (!Array.isArray(agentInfo?.permissions)) return undefined
      const rules: PermissionRule[] = [...agentInfo.permissions]
      try {
        const sessionRes = await this.ctx?.session?.get?.({ sessionID: sessionID as any })
        const sessionInfo = sessionRes?.data ?? sessionRes
        if (Array.isArray(sessionInfo?.permissions)) {
          rules.push(...sessionInfo.permissions)
        }
      } catch {}
      return rules
    } catch {
      return undefined
    }
  }

  private async handleServerRequest(
    s: SessionState,
    turn: TurnState,
    proc: BridgeAcpProcess,
    msg: any,
    agent: string,
  ): Promise<void> {
    if (msg?.method !== "session/request_permission") {
      proc.replyError(msg?.id, -32601, `Method not found: ${String(msg?.method ?? "unknown")}`)
      return
    }
    const cancelOutcome = () => ({ outcome: { outcome: "cancelled" } })
    const selectOutcome = (opt: any) => ({ outcome: { outcome: "selected", optionId: String(opt.optionId) } })

    if (turn.finished) {
      proc.replyResult(msg.id, cancelOutcome())
      return
    }

    const options: any[] = Array.isArray(msg?.params?.options) ? msg.params.options : []
    const allow =
      options.find((o) => o?.kind === "allow_once") ??
      options.find((o) => /^allow/i.test(String(o?.kind ?? ""))) ??
      options.find((o) => /allow/i.test(String(o?.optionId ?? "")))
    const deny =
      options.find((o) => o?.kind === "reject_once") ??
      options.find((o) => /^reject/i.test(String(o?.kind ?? ""))) ??
      options.find((o) => /deny|reject/i.test(String(o?.optionId ?? "")))
    if (!allow && !deny) {
      proc.replyError(msg.id, -32601, "No usable permission options were offered")
      return
    }

    const toolCall = msg?.params?.toolCall ?? {}
    const rawInput = toolCall.rawInput
    const rawCmd =
      typeof rawInput?.CommandLine === "string"
        ? rawInput.CommandLine
        : typeof rawInput?.command === "string"
          ? rawInput.command
          : undefined
    const command = rawCmd?.trim() || undefined
    const needsLiveRules =
      normalizeToolKind(toolCall) === "execute" &&
      Boolean(command) &&
      analyzeShellCommand(command!).opaque
    const liveRules = needsLiveRules ? await this.readLivePermissionRules(s.sessionID, agent) : undefined
    if (turn.finished) {
      proc.replyResult(msg.id, cancelOutcome())
      return
    }

    const plan = buildPermissionPlan(toolCall, s.cwd, { agent, liveRules })

    if (plan.immediateDenyReason) {
      proc.replyResult(msg.id, deny ? selectOutcome(deny) : cancelOutcome())
      return
    }

    if (!s.sessionID || s.sessionID === "__default__") {
      console.error("[antigravity-acp] permission request missing valid OpenCode sessionID", {
        sessionID: s.sessionID,
        kind: plan.kind,
        title: plan.title,
      })
      proc.replyResult(msg.id, deny ? selectOutcome(deny) : cancelOutcome())
      return
    }

    let cancelResolve: ((value: any) => void) | undefined
    const cancelled = new Promise<any>((resolve) => {
      cancelResolve = resolve
    })
    const cancelFn = () => cancelResolve?.(cancelOutcome())
    turn.permissionCancels.add(cancelFn)

    const decision = (async () => {
      try {
        for (const req of plan.requests) {
          if (turn.finished) return cancelOutcome()
          await this.ctx.permission.assert({
            sessionID: s.sessionID as any,
            agent: agent as any,
            action: req.action,
            resources: req.resources,
            ...(req.save && req.save.length > 0 ? { save: req.save } : {}),
            metadata: {
              tool: plan.title,
              kind: plan.kind,
              ...(plan.command ? { command: plan.command } : {}),
              ...(req.metadata ?? {}),
              ...(plan.inputSummary ? { input: plan.inputSummary } : {}),
              ...(rawInput !== undefined ? { rawInput } : {}),
            },
          })
        }
        return allow ? selectOutcome(allow) : cancelOutcome()
      } catch (err: any) {
        if (!isExpectedPermissionDenial(err)) {
          const text = String(err?.message ?? err ?? "")
          console.error("[antigravity-acp] permission.assert error", {
            sessionID: s.sessionID,
            agent,
            kind: plan.kind,
            error: text,
            err,
          })
        }
        return deny ? selectOutcome(deny) : cancelOutcome()
      }
    })()

    try {
      const outcome = await Promise.race([decision, cancelled])
      proc.replyResult(msg.id, outcome)
    } finally {
      turn.permissionCancels.delete(cancelFn)
    }
  }

  private async applyModelTarget(
    s: SessionState,
    proc: BridgeAcpProcess,
    acpSessionId: string,
    modelID: string,
    variant: string | undefined,
  ): Promise<void> {
    const model = this.catalog.find((m) => m.id === modelID) ?? this.catalog[0]
    if (!model) return
    const { acpModelId, thoughtLevel } = resolveModelTarget(model, variant)

    if (s.lastModelId !== acpModelId) {
      try {
        await proc.setModel(acpSessionId, acpModelId)
      } catch {
        await proc.setConfigOption(acpSessionId, "model", model.id).catch(() => undefined)
        if (thoughtLevel) {
          await proc.setConfigOption(acpSessionId, "thought_level", thoughtLevel).catch(() => undefined)
        }
      }
      s.lastModelId = acpModelId
    }

    if (variant && thoughtLevel === variant && s.lastVariant !== variant) {
      await proc.setConfigOption(acpSessionId, "thought_level", variant).catch(() => undefined)
    }
    s.lastVariant = thoughtLevel ?? ""
  }

  private async applySessionMode(
    s: SessionState,
    proc: BridgeAcpProcess,
    acpSessionId: string,
    agent: string,
  ): Promise<void> {
    const desiredMode = desiredAcpModeForAgent(agent)
    if (s.lastModeId === desiredMode) return
    try {
      await proc.setMode(acpSessionId, desiredMode)
      s.lastModeId = desiredMode
    } catch {
      try {
        await proc.setConfigOption(acpSessionId, "mode", desiredMode)
        s.lastModeId = desiredMode
      } catch (err) {
        console.warn("[antigravity-acp] failed to switch ACP session mode", {
          sessionID: s.sessionID,
          agent,
          desiredMode,
          error: String((err as any)?.message ?? err),
        })
      }
    }
  }

  private finalizeTurn(s: SessionState, turn: TurnState, result: any, notice?: string): void {
    if (turn.finished) return
    this.closeOpenBlocks(turn)
    for (const [callId, entry] of [...turn.activeTools]) {
      this.emit(turn, {
        type: "tool-result",
        toolCallId: callId,
        toolName: entry.name,
        result: { status: "unknown", message: "ACP did not report a final tool status." },
        isError: true,
        ...acpMeta(),
      })
    }
    turn.activeTools.clear()
    if (notice) {
      const id = `t_notice_${++turn.seq}`
      this.emit(turn, { type: "text-start", id, ...acpMeta() })
      this.emit(turn, { type: "text-delta", id, delta: notice })
      this.emit(turn, { type: "text-end", id, ...acpMeta() })
    }
    const hasRawUsage = result?.usage !== undefined && result?.usage !== null
    const turnContextUsed = hasRawUsage
      ? turn.contextUsed
      : turn.contextUsed !== undefined && turn.contextUsed !== s.lastContextUsed
        ? turn.contextUsed
        : undefined
    if (turnContextUsed !== undefined) s.lastContextUsed = turnContextUsed
    this.emit(turn, {
      type: "finish",
      finishReason: finishReasonFor(result?.stopReason),
      usage: buildUsage(result?.usage, turnContextUsed),
      ...acpMeta(),
    })
    turn.finished = true
    for (const cancel of [...turn.permissionCancels]) {
      try { cancel() } catch {}
    }
    turn.permissionCancels.clear()
    if (s.activeTurn === turn) s.activeTurn = undefined
    try {
      turn.controller?.close()
    } catch {}
    turn.controller = undefined
  }

  createLanguageModel(modelID: string): any {
    const bridge = this
    return {
      specificationVersion: "v3",
      provider: ACP_PROVIDER_ID,
      modelId: modelID,
      supportedUrls: {},
      async doGenerate(options: any) {
        const { stream } = await bridge.doStream(modelID, options)
        const reader = stream.getReader()
        const texts: string[] = []
        const reasoning: string[] = []
        let finish: any = { unified: "stop", raw: "end_turn" }
        let usage = buildUsage(undefined)
        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          if (value?.type === "text-delta") texts.push(value.delta)
          else if (value?.type === "reasoning-delta") reasoning.push(value.delta)
          else if (value?.type === "finish") {
            finish = value.finishReason
            usage = value.usage
          } else if (value?.type === "error") throw value.error
        }
        const content: any[] = []
        if (reasoning.length) content.push({ type: "reasoning", text: reasoning.join("") })
        if (texts.length) content.push({ type: "text", text: texts.join("") })
        return { content, finishReason: finish, usage, warnings: [] }
      },
      async doStream(options: any) {
        return bridge.doStream(modelID, options)
      },
    }
  }

  private cancelActiveTurn(s: SessionState): TurnState | undefined {
    const prev = s.activeTurn
    if (!prev) return undefined
    prev.abortController.abort()
    for (const cancel of [...prev.permissionCancels]) {
      try { cancel() } catch {}
    }
    prev.permissionCancels.clear()
    if (s.acpSessionId && s.proc && !s.proc.isClosed) {
      s.proc.notify("session/cancel", { sessionId: s.acpSessionId })
    }
    this.finalizeTurn(s, prev, { stopReason: "cancelled" })
    return prev
  }

  private emitCancelled(): any {
    return {
      stream: new ReadableStream<any>({
        start: (controller) => {
          const meta = { providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } }
          controller.enqueue({ type: "stream-start", warnings: [] })
          controller.enqueue({
            type: "finish",
            finishReason: finishReasonFor("cancelled"),
            usage: buildUsage(undefined),
            ...meta,
          })
          controller.close()
        },
      }),
    }
  }

  private async drainTurnAndProcess(s: SessionState, prevTurn: TurnState | undefined): Promise<void> {
    const timeoutMs = this.cancelDrainTimeoutMs
    const deadline = Date.now() + timeoutMs
    if (prevTurn) {
      let timer: NodeJS.Timeout | undefined
      try {
        await Promise.race([
          prevTurn.done,
          new Promise<void>((resolve) => {
            timer = setTimeout(resolve, timeoutMs)
            timer.unref?.()
          }),
        ])
      } finally {
        if (timer) clearTimeout(timer)
      }
    }
    const remainingMs = Math.max(1, deadline - Date.now())
    if (s.proc && !s.proc.isClosed) {
      const idle = await s.proc.waitForIdle(remainingMs)
      if (!idle && s.proc && !s.proc.isClosed) {
        console.warn("[antigravity-acp] timed out waiting for cancelled turn to drain; recycling process", {
          sessionID: s.sessionID,
        })
        const stuck = s.proc
        s.proc = undefined
        s.lastModelId = undefined
        s.lastVariant = undefined
        s.lastModeId = undefined
        void stuck.dispose().catch(() => undefined)
      }
    }
  }

  async doStream(modelID: string, options: any): Promise<any> {
    const headers: any = options?.headers ?? {}
    const sessionID = readHeader(headers, "x-opencode-session-id") ?? "__default__"
    const variant = readHeader(headers, "x-opencode-variant")
    const agent = readHeader(headers, "x-opencode-agent") ?? "build"
    const s = this.getOrCreate(sessionID)
    s.activeModelId = modelID
    const mediaRefs = s.pendingMediaRefs
    s.pendingMediaRefs = undefined
    const contextMessages = s.pendingContextMessages
    s.pendingContextMessages = undefined

    const epoch = ++s.turnEpoch
    const initialPrevTurn = this.cancelActiveTurn(s)

    const prevSetup = s.setupTail
    let releaseSetup!: () => void
    s.setupTail = new Promise<void>((resolve) => {
      releaseSetup = resolve
    })

    try {
      await prevSetup

      if (this.disposed) {
        return this.emitImmediate(
          sessionID,
          "Antigravity ACP plugin was reloaded. Send a new message to continue.",
          "plugin_reloaded",
        )
      }
      if (s.turnEpoch !== epoch || options?.abortSignal?.aborted) {
        return this.emitCancelled()
      }
      if (Date.now() < (await this.readCooldown())) {
        return this.emitImmediate(
          sessionID,
          "Antigravity quota cooldown is active. Try again shortly.",
          "quota_cooldown",
        )
      }

      const queuedPrevTurn = this.cancelActiveTurn(s)
      await this.drainTurnAndProcess(s, queuedPrevTurn ?? initialPrevTurn)

      if (this.disposed) {
        return this.emitImmediate(
          sessionID,
          "Antigravity ACP plugin was reloaded. Send a new message to continue.",
          "plugin_reloaded",
        )
      }
      if (s.turnEpoch !== epoch || options?.abortSignal?.aborted) {
        return this.emitCancelled()
      }

      s.cwd = await this.resolveCwd(sessionID, headers)
      let proc = s.proc
      try {
        if (!proc || proc.isClosed) {
          proc = this.createProcess(s.cwd)
          await proc.initialize()
          await proc.authenticate()
          let resumed = false
          const stored = s.acpSessionId
            ? {
                sessionId: s.acpSessionId,
                lastSyncedUserId: s.lastSyncedUserId,
                seeded: !s.needsHistorySeed,
              }
            : await this.readStoredSession(sessionID)
          if (stored) {
            try {
              const info = await proc.resumeSession(stored.sessionId, s.cwd)
              s.acpSessionId = String(info?.sessionId ?? stored.sessionId)
              s.lastModeId =
                typeof info?.modes?.currentModeId === "string" && info.modes.currentModeId
                  ? info.modes.currentModeId
                  : undefined
              s.lastSyncedUserId = stored.lastSyncedUserId
              s.needsHistorySeed = !stored.seeded
              resumed = true
            } catch {
              await this.clearStoredSessionId(sessionID)
              s.acpSessionId = undefined
              s.lastModeId = undefined
              s.lastSyncedUserId = undefined
              s.needsHistorySeed = false
            }
          }
          if (!resumed) {
            const info = await proc.newSession(s.cwd)
            s.acpSessionId = String(info?.sessionId ?? "")
            s.lastModeId =
              typeof info?.modes?.currentModeId === "string" && info.modes.currentModeId
                ? info.modes.currentModeId
                : undefined
            s.lastSyncedUserId = undefined
            s.needsHistorySeed = Boolean(s.acpSessionId)
            await this.storeSession(sessionID, s.acpSessionId, undefined, false)
          }
          s.proc = proc
        }
      } catch (err) {
        if (proc && !proc.isClosed) void proc.dispose().catch(() => undefined)
        s.proc = undefined
        s.acpSessionId = undefined
        s.lastModeId = undefined
        s.lastSyncedUserId = undefined
        s.needsHistorySeed = false
        return this.emitImmediate(
          sessionID,
          `Antigravity ACP could not start: ${String((err as any)?.message ?? err)}`,
          "startup_error",
        )
      }

      const activeProc = proc
      const acpSessionId = s.acpSessionId
      if (!acpSessionId) {
        return this.emitImmediate(
          sessionID,
          "Antigravity ACP session was not created. Retry the turn.",
          "session_missing",
        )
      }

      if (this.disposed) {
        return this.emitImmediate(
          sessionID,
          "Antigravity ACP plugin was reloaded. Send a new message to continue.",
          "plugin_reloaded",
        )
      }
      if (s.turnEpoch !== epoch || options?.abortSignal?.aborted) {
        return this.emitCancelled()
      }

      const abortController = new AbortController()
      let resolveDone!: () => void
      const done = new Promise<void>((resolve) => {
        resolveDone = resolve
      })
      const turn: TurnState = {
        seq: 0,
        activeTools: new Map(),
        permissionCancels: new Set(),
        finished: false,
        abortedOnQuota: false,
        abortController,
        done,
        resolveDone,
      }

      const onOuterAbort = () => {
        if (!turn.finished) {
          turn.abortController.abort()
          if (s.acpSessionId && !activeProc.isClosed) {
            activeProc.notify("session/cancel", { sessionId: s.acpSessionId })
          }
          this.finalizeTurn(s, turn, { stopReason: "cancelled" })
        }
      }
      if (options?.abortSignal) {
        options.abortSignal.addEventListener("abort", onOuterAbort, { once: true })
      }

      s.activeTurn = turn
      activeProc.setActiveSession(acpSessionId)
      activeProc.onUpdate = (params) => this.handleUpdate(s, turn, params)
      activeProc.onServerRequest = (msg) => {
        void this.handleServerRequest(s, turn, activeProc, msg, agent).catch((err) => {
          console.error("[antigravity-acp] server request handler failed", err)
          if (msg?.id !== undefined) {
            activeProc.replyError(msg.id, -32603, "Internal permission handler error")
          }
        })
      }
      activeProc.onAbortRequest = () => {
        for (const cancel of [...turn.permissionCancels]) {
          try { cancel() } catch {}
        }
        turn.permissionCancels.clear()
      }

      const stream = new ReadableStream<any>({
        start: (controller) => {
          turn.controller = controller
          controller.enqueue({ type: "stream-start", warnings: [] })
        },
        cancel: () => {
          if (!turn.finished) {
            turn.abortController.abort()
            activeProc.notify("session/cancel", { sessionId: acpSessionId })
            this.finalizeTurn(s, turn, { stopReason: "cancelled" })
          }
        },
      })

      void (async () => {
        try {
          await this.applyModelTarget(s, activeProc, acpSessionId, modelID, variant)
          await this.applySessionMode(s, activeProc, acpSessionId, agent)
          if (turn.finished || s.activeTurn !== turn || turn.abortController.signal.aborted) {
            this.finalizeTurn(s, turn, { stopReason: "cancelled" })
            return
          }
          const modelEntry = this.catalog.find((m) => m.id === modelID)
          const maxHistoryChars = historyCharBudgetForContextLimit(modelEntry?.contextLimit)
          const includeHistory = Boolean(s.needsHistorySeed)
          const idSourceMessages = contextMessages ?? (Array.isArray(options?.prompt) ? options.prompt : undefined)
          const interveningMessages =
            !includeHistory && s.lastSyncedUserId && idSourceMessages
              ? extractInterveningMessages(idSourceMessages, s.lastSyncedUserId)
              : undefined
          const blocks = buildPromptBlocks(options?.prompt, {
            stageFile: (bytes, filename, mediaType) =>
              this.stageAttachment(s, bytes, filename, mediaType),
            mediaRefs,
            includeHistory,
            interveningMessages,
            maxHistoryChars,
          })
          const nextSyncedUserId = latestUserTurnId(idSourceMessages)
          const result = await activeProc.prompt(acpSessionId, blocks, turn.abortController.signal)
          if (!turn.abortedOnQuota && s.acpSessionId === acpSessionId) {
            let shouldPersist = false
            if (includeHistory && s.needsHistorySeed) {
              s.needsHistorySeed = false
              shouldPersist = true
            }
            if (nextSyncedUserId && nextSyncedUserId !== s.lastSyncedUserId) {
              s.lastSyncedUserId = nextSyncedUserId
              shouldPersist = true
            }
            if (shouldPersist) {
              await this.storeSession(sessionID, acpSessionId, s.lastSyncedUserId, !s.needsHistorySeed)
            }
          }
          this.finalizeTurn(s, turn, result)
        } catch (err: any) {
          if (isAbortError(err)) {
            this.finalizeTurn(s, turn, { stopReason: "cancelled" })
            return
          }
          if (QUOTA_PATTERN.test(String(err?.message ?? ""))) {
            await this.tripCooldown(String(err?.message ?? ""))
          }
          this.emit(turn, { type: "error", error: err })
          this.finalizeTurn(s, turn, { stopReason: "error" })
        } finally {
          if (options?.abortSignal) {
            options.abortSignal.removeEventListener("abort", onOuterAbort)
          }
          turn.resolveDone()
        }
      })()

      return { stream }
    } finally {
      releaseSetup()
    }
  }

  handleEvent(evt: any): void {
    if (this.disposed) return
    const sessionID = String(evt?.data?.sessionID ?? evt?.sessionID ?? "")
    if (!sessionID || !this.sessions.has(sessionID)) return
    const s = this.sessions.get(sessionID)
    if (!s) return
    if (evt.type === "session.deleted") {
      void this.disposeSession(s)
      return
    }
    if (s.activeTurn && (evt.type === "session.execution.interrupted" || evt.type === "session.execution.failed")) {
      this.cancelActiveTurn(s)
    }
  }

  async disposeSession(s: SessionState): Promise<void> {
    const prevTurn = this.cancelActiveTurn(s)
    if (prevTurn) {
      await Promise.race([
        prevTurn.done,
        new Promise<void>((resolve) => {
          const t = setTimeout(resolve, 250)
          t.unref?.()
        }),
      ])
    }
    const proc = s.proc
    const sessionId = s.acpSessionId
    const stagedDir = s.stagedDir
    s.proc = undefined
    s.acpSessionId = undefined
    s.lastModeId = undefined
    s.stagedDir = undefined
    s.pendingMediaRefs = undefined
    s.pendingContextMessages = undefined
    s.lastSyncedUserId = undefined
    s.needsHistorySeed = false
    if (proc) {
      try {
        if (sessionId) await proc.closeSession(sessionId)
      } catch {}
      await proc.dispose().catch(() => undefined)
    }
    if (stagedDir) {
      try {
        fs.rmSync(stagedDir, { recursive: true, force: true })
      } catch {}
    }
    this.sessions.delete(s.sessionID)
  }

  async disposeAll(): Promise<void> {
    this.disposed = true
    for (const s of [...this.sessions.values()]) await this.disposeSession(s)
  }
}

function waitWithAbort(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted || ms <= 0) return Promise.resolve()
  return new Promise<void>((resolve) => {
    let timer: NodeJS.Timeout | undefined
    const finish = () => {
      if (timer) clearTimeout(timer)
      signal.removeEventListener("abort", finish)
      resolve()
    }
    signal.addEventListener("abort", finish, { once: true })
    timer = setTimeout(finish, ms)
  })
}

const UNSUPPORTED_EVENT_PATTERNS: readonly RegExp[] = [
  // "unknown event type", "unsupported form event type", "unrecognized event_types",
  // or "invalid subscription event" (not "invalid event payload", "unknown event handler",
  // "invalid session event", or "unknown host event").
  /\b(?:unknown|unsupported|unrecognized|invalid)\s+(?:(?:form|subscription)\s+)?events?(?:[\s_-]types?\b|(?=$|[:;,.)!?\]]))/i,
  // "event type not supported", "event type 'form.replied' is not recognized/known/supported",
  // "event_types are not supported"
  /\bevent[\s_-]types?\b(?:\s+['"`]?[\w.-]+['"`]?)?\s+(?:is\s+|are\s+)?(?:not\s+(?:supported|recognized|known)|unsupported|unknown|unrecognized|invalid)\b/i,
  // Structured error codes / names: UnknownEventType, UNSUPPORTED_EVENT_TYPE,
  // EVENT_TYPE_NOT_SUPPORTED, EventTypeNotSupported
  /\b(?:(?:unknown|unsupported|unrecognized|invalid)[_-]?event[_-]?types?|event[_-]?types?[_-]?(?:not[_-]?(?:supported|recognized|known)|unsupported|unknown|unrecognized|invalid))/i,
]

function isUnsupportedEventTypeError(err: unknown): boolean {
  const visited = new Set<unknown>()
  const queue: Array<{ value: unknown; depth: number }> = [{ value: err, depth: 0 }]
  while (queue.length > 0) {
    const { value: cur, depth } = queue.shift()!
    if (cur === undefined || cur === null || depth >= 4 || visited.has(cur)) continue
    visited.add(cur)
    const e = cur as any
    const text =
      typeof cur === "object"
        ? [e.code, e._tag, e.name, e.message]
            .filter((v): v is string => typeof v === "string" && v.length > 0)
            .join(" ")
        : String(cur)
    if (UNSUPPORTED_EVENT_PATTERNS.some((re) => re.test(text))) return true
    if (typeof cur === "object") {
      if (e.error !== undefined) queue.push({ value: e.error, depth: depth + 1 })
      if (e.cause !== undefined) queue.push({ value: e.cause, depth: depth + 1 })
    }
  }
  return false
}

/**
 * Subscribe separately to session lifecycle events and form events so an
 * unsupported form subscription cannot silence core session cleanup.
 */
export function subscribeBridgeEvents(
  ctx: any,
  bridge: Pick<Bridge, "disposed" | "handleEvent">,
  signal: AbortSignal,
  options?: { retryBaseMs?: number; maxRetries?: number; minHealthyMs?: number },
): void {
  if (typeof ctx?.event?.subscribe !== "function") {
    console.warn("[antigravity-acp] event subscription unavailable", {
      reason: "ctx.event.subscribe is not a function",
    })
    return
  }
  const retryBaseMs = options?.retryBaseMs ?? 1_000
  const maxRetries = options?.maxRetries ?? 3
  const minHealthyMs = options?.minHealthyMs ?? 30_000

  const startStream = (label: "session" | "form", types: readonly string[]) => {
    void (async () => {
      let retries = 0
      let everDelivered = false
      // Returns true when the caller should resubscribe after a bounded backoff.
      const backoffOrGiveUp = async (startedAt: number): Promise<boolean> => {
        if (Date.now() - startedAt >= minHealthyMs) retries = 0
        if (retries >= maxRetries) {
          console.warn("[antigravity-acp] event subscription gave up", { stream: label, retries })
          return false
        }
        const delayMs = Math.min(5_000, retryBaseMs * 2 ** retries)
        retries++
        await waitWithAbort(delayMs, signal)
        return !bridge.disposed && !signal.aborted
      }
      while (!bridge.disposed && !signal.aborted) {
        const startedAt = Date.now()
        try {
          // Awaited like every other ctx RPC: the host may return a Promise of
          // an async iterable, and awaiting a plain iterable is an identity.
          const sub = await ctx.event.subscribe({ signal, types: [...types] })
          if (!sub || typeof sub[Symbol.asyncIterator] !== "function") {
            throw new Error("event subscribe did not return an async iterable")
          }
          for await (const evt of sub) {
            if (bridge.disposed || signal.aborted) return
            everDelivered = true
            try {
              bridge.handleEvent(evt)
            } catch (handlerErr: any) {
              console.warn("[antigravity-acp] event handler error", {
                stream: label,
                error: String(handlerErr?.message ?? handlerErr ?? ""),
              })
            }
          }
          if (bridge.disposed || signal.aborted) return
          // Normal iterator completion (host closed/restarted the stream) is
          // retryable too, not a silent permanent death.
          console.warn("[antigravity-acp] event subscription ended", { stream: label })
          if (!(await backoffOrGiveUp(startedAt))) return
        } catch (err: any) {
          if (bridge.disposed || signal.aborted) return
          console.warn("[antigravity-acp] event subscription error", {
            stream: label,
            error: String(err?.message ?? err ?? ""),
          })
          // Permanent bail on unsupported event types is form-only: form events
          // can fall back to polling, whereas the session stream has no fallback
          // and must never be disabled by an error merely mentioning "unknown".
          if (label === "form" && !everDelivered && isUnsupportedEventTypeError(err)) {
            console.warn("[antigravity-acp] event subscription disabled", {
              stream: label,
              reason: "unsupported event type",
            })
            return
          }
          if (!(await backoffOrGiveUp(startedAt))) return
        }
      }
    })()
  }

  startStream("session", SESSION_EVENT_TYPES)
  startStream("form", FORM_EVENT_TYPES)
}
