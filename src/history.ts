export const DEFAULT_MAX_HISTORY_CHARS = 100_000
export const MIN_HISTORY_CHARS = 32_000
export const MAX_HISTORY_CHARS = 400_000

export function historyCharBudgetForContextLimit(contextLimit: number | undefined): number {
  if (typeof contextLimit !== "number" || !Number.isFinite(contextLimit) || contextLimit <= 0) {
    return DEFAULT_MAX_HISTORY_CHARS
  }
  // ~20% of token window assuming ~4 chars/token (0.20 * 4 = 0.80 chars/token), clamped to [32K, 400K].
  return Math.max(MIN_HISTORY_CHARS, Math.min(MAX_HISTORY_CHARS, Math.round(contextLimit * 0.8)))
}

export type FormatPriorHistoryOptions = {
  maxChars?: number
  maxToolInputChars?: number
  maxToolResultChars?: number
  mode?: "prior" | "intervening"
}

type HistoryEntry = {
  roleLabel: "User" | "Assistant" | "Tool"
  body: string
}

function truncateText(text: string, maxChars: number): string {
  if (maxChars <= 0) return ""
  if (text.length <= maxChars) return text
  const suffix = "...[truncated]"
  if (maxChars <= suffix.length) return text.slice(0, maxChars)
  return `${text.slice(0, maxChars - suffix.length)}${suffix}`
}

function safeJsonStringify(value: unknown): string {
  try {
    const serialized = JSON.stringify(value)
    return serialized === undefined ? String(value) : serialized
  } catch {
    return String(value)
  }
}

function collapseSummary(text: string, maxChars: number): string {
  return truncateText(text.replace(/\s+/g, " ").trim(), maxChars)
}

function compactToolInput(value: unknown, maxChars: number): string {
  if (value === undefined) return ""
  const raw = typeof value === "string" ? value : safeJsonStringify(value)
  return collapseSummary(raw, maxChars)
}

function extractToolValueText(value: unknown): string {
  if (value === undefined || value === null) return ""
  if (typeof value === "string") return value
  if (Array.isArray(value)) {
    return value
      .map((item) => {
        if (item && typeof item === "object") {
          const obj = item as Record<string, unknown>
          if (obj.type === "text" && typeof obj.text === "string") return obj.text
          if (obj.type === "media") return "[media]"
        }
        return extractToolValueText(item)
      })
      .filter((s) => s.length > 0)
      .join(" ")
  }
  if (typeof value === "object") {
    const obj = value as Record<string, unknown>
    if ((obj.type === "text" || obj.type === "error-text") && typeof obj.value === "string") {
      return obj.value
    }
    if ((obj.type === "json" || obj.type === "error-json") && "value" in obj) {
      return safeJsonStringify(obj.value)
    }
    if (obj.type === "content" && Array.isArray(obj.value)) {
      return extractToolValueText(obj.value)
    }
    if (obj.type === "execution-denied") {
      return typeof obj.reason === "string" && obj.reason ? obj.reason : "denied"
    }
    if ("error" in obj || "content" in obj) {
      const parts: string[] = []
      if (obj.error !== undefined && obj.error !== null) {
        if (
          typeof obj.error === "object" &&
          typeof (obj.error as Record<string, unknown>).message === "string" &&
          (obj.error as Record<string, unknown>).message
        ) {
          parts.push(String((obj.error as Record<string, unknown>).message))
        } else {
          const errStr = extractToolValueText(obj.error)
          if (errStr) parts.push(errStr)
        }
      }
      if (Array.isArray(obj.content)) {
        const contentStr = extractToolValueText(obj.content)
        if (contentStr) parts.push(contentStr)
      }
      if (parts.length > 0) return parts.join(" ")
    }
    if (typeof obj.message === "string" && obj.message) {
      return obj.message
    }
    return safeJsonStringify(obj)
  }
  return String(value)
}

function formatToolResultLine(part: any, maxChars: number): string {
  const toolName = String(part?.toolName ?? part?.name ?? "tool")
  const out = part?.output
  const res = part?.result
  const isError =
    part?.isError === true ||
    part?.resultType === "error" ||
    out?.type === "error-text" ||
    out?.type === "error-json"
  const prefix = isError ? "error: " : ""
  const rawSummary = extractToolValueText(out !== undefined ? out : res)
    .replace(/\s+/g, " ")
    .trim()
  const body = rawSummary || (isError ? "failed" : "completed")
  const summary = truncateText(`${prefix}${body}`, maxChars)
  return `[Tool result (${toolName}): ${summary}]`
}

function formatUserEntry(msg: any): HistoryEntry | undefined {
  if (typeof msg?.content === "string") {
    const text = msg.content.trim()
    return text ? { roleLabel: "User", body: text } : undefined
  }
  if (!Array.isArray(msg?.content)) return undefined

  const lines: string[] = []
  let prevWasAttachedFile = false

  for (const part of msg.content) {
    if (!part || typeof part !== "object") continue
    if (part.type === "text" && typeof part.text === "string") {
      const text = part.text.trim()
      if (text) {
        lines.push(text)
        prevWasAttachedFile = text.startsWith("Attached file:")
      } else {
        prevWasAttachedFile = false
      }
      continue
    }
    if (part.type === "file" || part.type === "media") {
      if (!prevWasAttachedFile) {
        const filename = typeof part.filename === "string" ? part.filename.trim() : ""
        const rawMediaType = part.mediaType ?? part.media?.mediaType
        const mediaType = typeof rawMediaType === "string" ? rawMediaType.trim() : ""
        const label = filename || mediaType || "file"
        lines.push(`[Attached file: ${label}]`)
      }
      prevWasAttachedFile = false
      continue
    }
    prevWasAttachedFile = false
  }

  const body = lines.join("\n").trim()
  return body ? { roleLabel: "User", body } : undefined
}

function formatAssistantEntry(
  msg: any,
  maxToolInputChars: number,
  maxToolResultChars: number,
): HistoryEntry | undefined {
  if (typeof msg?.content === "string") {
    const text = msg.content.trim()
    return text && text !== "[Prior assistant step]" ? { roleLabel: "Assistant", body: text } : undefined
  }
  if (!Array.isArray(msg?.content)) return undefined

  const lines: string[] = []
  for (const part of msg.content) {
    if (!part || typeof part !== "object") continue
    if (part.type === "reasoning") continue
    if (part.type === "text" && typeof part.text === "string") {
      const text = part.text.trim()
      if (text && text !== "[Prior assistant step]") lines.push(text)
      continue
    }
    if (part.type === "tool-call") {
      const toolName = String(part.toolName ?? part.name ?? "tool")
      const input = part.input !== undefined ? part.input : part.args
      const compact = compactToolInput(input, maxToolInputChars)
      lines.push(compact ? `[Tool call: ${toolName}(${compact})]` : `[Tool call: ${toolName}]`)
      continue
    }
    if (part.type === "tool-result") {
      lines.push(formatToolResultLine(part, maxToolResultChars))
    }
  }

  const body = lines.join("\n").trim()
  return body ? { roleLabel: "Assistant", body } : undefined
}

function appendToolEntry(entries: HistoryEntry[], msg: any, maxToolResultChars: number): void {
  if (!Array.isArray(msg?.content)) return
  const toolLines: string[] = []
  for (const part of msg.content) {
    if (!part || typeof part !== "object") continue
    if (part.type === "tool-result") {
      toolLines.push(formatToolResultLine(part, maxToolResultChars))
    }
  }
  if (toolLines.length === 0) return

  const chunk = toolLines.join("\n")
  const prev = entries[entries.length - 1]
  if (prev && prev.roleLabel === "Assistant") {
    prev.body = `${prev.body}\n${chunk}`
  } else {
    entries.push({ roleLabel: "Tool", body: chunk })
  }
}

function omissionMarker(count: number): string {
  return `[... ${count} earlier message(s) omitted due to history size limit ...]`
}

// Keep the opening entry (capped at ~20% of maxChars up to 4,000 chars) and greedily pack
// the newest tail entries backward, inserting an omission marker when middle turns are skipped
// (or truncating the final entry if no full tail entry fits).
function enforceBudget(rendered: readonly string[], maxChars: number): string {
  if (maxChars <= 0) return ""
  const joined = rendered.join("\n\n")
  if (joined.length <= maxChars) return joined
  if (rendered.length === 1) return truncateText(rendered[0]!, maxChars)

  const headTarget = Math.max(Math.min(80, maxChars), Math.min(4_000, Math.floor(maxChars * 0.2)))
  const headCap = Math.min(rendered[0]!.length, headTarget)
  const headText = rendered[0]!.length > headCap ? truncateText(rendered[0]!, headCap) : rendered[0]!

  const tail: string[] = []
  let tailChars = 0

  for (let i = rendered.length - 1; i >= 1; i--) {
    const entry = rendered[i]!
    const nextTailChars = tailChars + (tail.length > 0 ? 2 : 0) + entry.length
    const remainingOmitted = i - 1
    const markerCost = remainingOmitted > 0 ? 2 + omissionMarker(remainingOmitted).length : 0
    if (headText.length + markerCost + 2 + nextTailChars <= maxChars) {
      tail.unshift(entry)
      tailChars = nextTailChars
    } else {
      break
    }
  }

  if (tail.length === 0) {
    const remainingOmitted = rendered.length - 2
    const candidateMarker = remainingOmitted > 0 ? omissionMarker(remainingOmitted) : undefined
    const markerText =
      candidateMarker && headText.length + 2 + candidateMarker.length <= maxChars
        ? candidateMarker
        : undefined
    const markerCost = markerText ? 2 + markerText.length : 0
    const availableForLast = Math.max(0, maxChars - headText.length - markerCost - 2)
    const lastTruncated = truncateText(rendered[rendered.length - 1]!, availableForLast)
    return [headText, ...(markerText ? [markerText] : []), ...(lastTruncated ? [lastTruncated] : [])].join("\n\n")
  }

  const omittedCount = rendered.length - 1 - tail.length
  return [headText, ...(omittedCount > 0 ? [omissionMarker(omittedCount)] : []), ...tail].join("\n\n")
}

/**
 * Serialize prior conversation turns (excluding outer system messages and reasoning)
 * into a bounded text block for seeding a fresh Antigravity ACP session.
 */
export function formatPriorHistory(
  messages: readonly any[],
  options?: FormatPriorHistoryOptions,
): string | undefined {
  if (!Array.isArray(messages) || messages.length === 0) return undefined

  const maxChars = options?.maxChars ?? DEFAULT_MAX_HISTORY_CHARS
  const maxToolInputChars = options?.maxToolInputChars ?? 240
  const maxToolResultChars = options?.maxToolResultChars ?? 400
  const entries: HistoryEntry[] = []

  for (const msg of messages) {
    if (!msg || typeof msg !== "object") continue
    if (msg.role === "system") continue
    if (msg.role === "user") {
      const entry = formatUserEntry(msg)
      if (entry) entries.push(entry)
    } else if (msg.role === "assistant") {
      const entry = formatAssistantEntry(msg, maxToolInputChars, maxToolResultChars)
      if (entry) entries.push(entry)
    } else if (msg.role === "tool") {
      appendToolEntry(entries, msg, maxToolResultChars)
    }
  }

  if (entries.length === 0) return undefined

  const rendered = entries.map((e) => `[${e.roleLabel}]\n${e.body}`)
  const body = enforceBudget(rendered, maxChars)
  if (!body) return undefined

  if (options?.mode === "intervening") {
    return [
      "<intervening_conversation>",
      "The following conversation turns took place in this OpenCode session (for example, using another model) since this Antigravity session's previous turn. Use them as context for the user's message below.",
      "",
      body,
      "</intervening_conversation>",
    ].join("\n")
  }

  return [
    "<prior_conversation>",
    "The following is prior conversation history from this OpenCode session before this fresh Antigravity session started. Use it as context for the user's message below.",
    "",
    body,
    "</prior_conversation>",
  ].join("\n")
}

/**
 * Collect the indices of the trailing `user` turn run.
 *
 * Only `assistant`/`tool` messages delimit turns; `system` messages are skipped as transparent so
 * interleaved OpenCode notices between inline comments or queued user prompts merge into one
 * prompt. Note: for `[u1, system, u2]` with no assistant/tool record between `u1` and `u2` (for
 * instance, a cancelled first turn that left no assistant record), both `u1` and `u2` are grouped
 * into `[0, 2]`, so `extractInterveningMessages(..., "u1")` returns `[]` while
 * `buildPromptBlocks` sends both `u1` and `u2`. Shared across `sanitizeContextMessages` (media-ref
 * scoping), `buildPromptBlocks` (prompt merging and prior-history cutoff), and
 * `extractInterveningMessages`/`latestUserTurnId` (sync anchoring).
 */
export function findLatestUserTurnIndices(messages: readonly any[]): number[] {
  let lastUser = -1
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i]?.role === "user") {
      lastUser = i
      break
    }
  }
  if (lastUser < 0) return []
  const indices: number[] = []
  for (let i = lastUser; i >= 0; i--) {
    const msg = messages[i]
    if (!msg || msg.role === "system") continue
    if (msg.role === "user") {
      indices.push(i)
      continue
    }
    break
  }
  return indices.reverse()
}

export function latestUserTurnId(messages: readonly any[] | undefined): string | undefined {
  if (!Array.isArray(messages) || messages.length === 0) return undefined
  const userIndices = findLatestUserTurnIndices(messages)
  for (let i = userIndices.length - 1; i >= 0; i--) {
    const id = messages[userIndices[i]!]?.id
    if (typeof id === "string" && id.length > 0) return id
  }
  return undefined
}

/**
 * Locate the last OpenCode user message ID previously sent to ACP and return any
 * intervening turns (starting at the first subsequent user message) before the
 * current user turn.
 */
export function extractInterveningMessages(
  messages: readonly any[],
  lastSyncedUserId: string | undefined,
): any[] {
  if (!lastSyncedUserId || !Array.isArray(messages) || messages.length === 0) return []
  const userIndices = findLatestUserTurnIndices(messages)
  const currentTurnStart = userIndices.length > 0 ? userIndices[0]! : messages.length

  let anchorIdx = -1
  for (let i = currentTurnStart - 1; i >= 0; i--) {
    if (messages[i]?.id === lastSyncedUserId) {
      anchorIdx = i
      break
    }
  }
  if (anchorIdx < 0) return []

  // Skip all non-user messages belonging to the synced turn (assistant replies,
  // tool results, and interleaved system notices) and start at the first user message.
  let cursor = anchorIdx + 1
  while (cursor < currentTurnStart && messages[cursor]?.role !== "user") {
    cursor++
  }
  if (cursor >= currentTurnStart) return []
  return messages.slice(cursor, currentTurnStart)
}
