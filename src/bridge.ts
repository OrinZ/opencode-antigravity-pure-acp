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

const CATALOG_KEY = "antigravity-acp:model-catalog:v2"
const COOLDOWN_KEY = "antigravity-acp:cooldown"
const SESSION_PREFIX = "antigravity-acp:session:"
const CATALOG_TTL_MS = 6 * 60 * 60 * 1000
const QUOTA_PATTERN = /RESOURCE_EXHAUSTED|Individual quota reached|\(code 429\)|\(code 403\)|PERMISSION_DENIED|API error \(attempt \d+\)/i

type SessionState = {
  sessionID: string
  cwd: string
  proc?: AcpProcess
  acpSessionId?: string
  activeModelId?: string
  lastModelId?: string
  lastVariant?: string
  lastContextUsed?: number
  activeTurn?: TurnState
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

export function fileDataToBase64(data: any): string | undefined {
  if (data instanceof Uint8Array) return Buffer.from(data).toString("base64")
  if (typeof data !== "string") return undefined
  if (data.startsWith("data:")) {
    const match = /^data:[^;]+;base64,(.*)$/s.exec(data)
    return match?.[1] || undefined
  }
  if (data.includes("://") || data.includes("\\") || /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(data)) return undefined
  if (data.length < 32 || data.length % 4 !== 0) return undefined
  return /^[A-Za-z0-9+/]*={0,2}$/.test(data) ? data : undefined
}

export function buildPromptBlocks(prompt: any): AcpContentBlock[] {
  const messages: any[] = Array.isArray(prompt) ? prompt.filter((m) => m && m.role !== "system") : []
  let lastUser = -1
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === "user") {
      lastUser = i
      break
    }
  }
  const blocks: AcpContentBlock[] = []
  const user = lastUser >= 0 ? messages[lastUser] : undefined
  if (user && Array.isArray(user.content)) {
    for (const part of user.content) {
      if (!part || typeof part !== "object") continue
      if (part.type === "text" && typeof part.text === "string" && part.text.length > 0) {
        blocks.push({ type: "text", text: part.text })
      } else if (part.type === "file") {
        const media = String(part.mediaType ?? "")
        const b64 = fileDataToBase64(part.data)
        if (media.startsWith("image/") && b64) {
          blocks.push({ type: "image", data: b64, mimeType: media })
        } else {
          blocks.push({ type: "text", text: `[Attached file: ${part.filename ?? (media || "file")}]` })
        }
      }
    }
  }
  if (blocks.length === 0) blocks.push({ type: "text", text: "Continue." })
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

export class Bridge {
  catalog: AcpDiscoveredModel[] = fallbackCatalog()
  disposed = false
  fallbackCwd: string
  ctx: any
  onCatalogChanged: CatalogChange
  sessions = new Map<string, SessionState>()

  constructor(ctx: any, fallbackCwd: string, onCatalogChanged: CatalogChange) {
    this.ctx = ctx
    this.fallbackCwd = fallbackCwd
    this.onCatalogChanged = onCatalogChanged
  }

  async loadCatalog(): Promise<boolean> {
    try {
      const cached = await this.ctx.storage.get(CATALOG_KEY)
      if (cached && Array.isArray(cached.models) && cached.models.length > 0) {
        this.catalog = cached.models
        const hasAllLimits = cached.models.every(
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
      s = { sessionID, cwd: this.fallbackCwd }
      this.sessions.set(sessionID, s)
    }
    return s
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

  private async readStoredSessionId(sessionID: string): Promise<string | undefined> {
    try {
      const value = await this.ctx.storage.get(`${SESSION_PREFIX}${sessionID}`)
      return typeof value === "string" && value ? value : undefined
    } catch {
      return undefined
    }
  }

  private async storeSessionId(sessionID: string, acpSessionId: string): Promise<void> {
    if (!acpSessionId) return
    try {
      await this.ctx.storage.set(`${SESSION_PREFIX}${sessionID}`, acpSessionId)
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

  private async handleServerRequest(
    s: SessionState,
    turn: TurnState,
    proc: AcpProcess,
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
    const title = String(toolCall.title ?? toolCall.name ?? "Antigravity tool")
    const kind = String(toolCall.kind ?? toolCall.name ?? "tool")
    const rawInput = toolCall.rawInput
    const rawCmd =
      typeof rawInput?.CommandLine === "string"
        ? rawInput.CommandLine
        : typeof rawInput?.command === "string"
          ? rawInput.command
          : undefined
    const command = rawCmd?.trim() || undefined

    const resources: string[] = []
    const locations = toolCall.locations
    if (Array.isArray(locations)) {
      for (const loc of locations) {
        if (typeof loc?.path === "string" && loc.path) resources.push(loc.path)
      }
    }
    if (resources.length === 0) resources.push(command ?? title)

    if (!s.sessionID || s.sessionID === "__default__") {
      console.error("[antigravity-acp] permission request missing valid OpenCode sessionID", {
        sessionID: s.sessionID,
        kind,
        title,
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
        await this.ctx.permission.assert({
          sessionID: s.sessionID as any,
          agent: agent as any,
          action: `antigravity.${kind}`,
          resources,
          metadata: {
            tool: title,
            kind,
            ...(command ? { command } : {}),
            ...(rawInput !== undefined ? { rawInput } : {}),
          },
        })
        return allow ? selectOutcome(allow) : cancelOutcome()
      } catch (err: any) {
        const tag = String(err?._tag ?? err?.name ?? "")
        const text = String(err?.message ?? err ?? "")
        const expectedDenial =
          tag === "Permission.DeclinedError" ||
          tag === "Permission.CorrectedError" ||
          tag === "Permission.BlockedError" ||
          /declined|denied|blocked|rejected/i.test(text)
        if (!expectedDenial) {
          console.error("[antigravity-acp] permission.assert error", {
            sessionID: s.sessionID,
            agent,
            kind,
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
    proc: AcpProcess,
    acpSessionId: string,
    modelID: string,
    variant: string | undefined,
  ): Promise<void> {
    const model = this.catalog.find((m) => m.id === modelID) ?? this.catalog[0]
    if (!model) return
    const chosen = variant
      ? model.variants.find((v) => v.id === variant) ?? model.variants.find((v) => v.id === "high") ?? model.variants[0]
      : model.variants.find((v) => v.id === "high") ?? model.variants[0]
    const acpModelId = chosen?.acpModelId ?? model.defaultAcpModelId

    if (s.lastModelId !== acpModelId) {
      try {
        await proc.setModel(acpSessionId, acpModelId)
      } catch {
        await proc.setConfigOption(acpSessionId, "model", model.id).catch(() => undefined)
        if (chosen?.id && chosen.id !== "default") {
          await proc.setConfigOption(acpSessionId, "thought_level", chosen.id).catch(() => undefined)
        }
      }
      s.lastModelId = acpModelId
    }

    if (variant && s.lastVariant !== variant) {
      await proc.setConfigOption(acpSessionId, "thought_level", variant).catch(() => undefined)
    }
    s.lastVariant = variant ?? ""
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

  async doStream(modelID: string, options: any): Promise<any> {
    const headers: any = options?.headers ?? {}
    const sessionID = readHeader(headers, "x-opencode-session-id") ?? "__default__"
    const variant = readHeader(headers, "x-opencode-variant")
    const agent = readHeader(headers, "x-opencode-agent") ?? "build"
    const s = this.getOrCreate(sessionID)
    s.activeModelId = modelID

    if (this.disposed) {
      return this.emitImmediate(sessionID, "Antigravity ACP plugin was reloaded. Send a new message to continue.", "plugin_reloaded")
    }
    if (Date.now() < (await this.readCooldown())) {
      return this.emitImmediate(sessionID, "Antigravity quota cooldown is active. Try again shortly.", "quota_cooldown")
    }

    s.cwd = await this.resolveCwd(sessionID, headers)
    let proc = s.proc
    try {
      if (!proc || proc.isClosed) {
        proc = new AcpProcess({ cwd: s.cwd })
        await proc.initialize()
        await proc.authenticate()
        let resumed = false
        const stored = await this.readStoredSessionId(sessionID)
        if (stored) {
          try {
            const info = await proc.resumeSession(stored, s.cwd)
            s.acpSessionId = String(info?.sessionId ?? stored)
            resumed = true
          } catch {
            await this.clearStoredSessionId(sessionID)
            s.acpSessionId = undefined
          }
        }
        if (!resumed) {
          const info = await proc.newSession(s.cwd)
          s.acpSessionId = String(info?.sessionId ?? "")
          await this.storeSessionId(sessionID, s.acpSessionId)
        }
        s.proc = proc
      }
    } catch (err) {
      if (proc && !proc.isClosed) void proc.dispose().catch(() => undefined)
      s.proc = undefined
      s.acpSessionId = undefined
      return this.emitImmediate(sessionID, `Antigravity ACP could not start: ${String((err as any)?.message ?? err)}`, "startup_error")
    }

    const activeProc = proc
    const acpSessionId = s.acpSessionId
    if (!acpSessionId) {
      return this.emitImmediate(sessionID, "Antigravity ACP session was not created. Retry the turn.", "session_missing")
    }

    const turn: TurnState = {
      seq: 0,
      activeTools: new Map(),
      permissionCancels: new Set(),
      finished: false,
      abortedOnQuota: false,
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
          activeProc.notify("session/cancel", { sessionId: acpSessionId })
          this.finalizeTurn(s, turn, { stopReason: "cancelled" })
        }
      },
    })

    void (async () => {
      try {
        await this.applyModelTarget(s, activeProc, acpSessionId, modelID, variant)
        const result = await activeProc.prompt(acpSessionId, buildPromptBlocks(options?.prompt), options?.abortSignal)
        this.finalizeTurn(s, turn, result)
      } catch (err: any) {
        if (isAbortError(err)) {
          this.finalizeTurn(s, turn, { stopReason: "cancelled" })
          return
        }
        if (QUOTA_PATTERN.test(String(err?.message ?? ""))) await this.tripCooldown(String(err?.message ?? ""))
        this.emit(turn, { type: "error", error: err })
        this.finalizeTurn(s, turn, { stopReason: "error" })
      }
    })()

    return { stream }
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
      if (s.acpSessionId) s.proc?.notify("session/cancel", { sessionId: s.acpSessionId })
      this.finalizeTurn(s, s.activeTurn, { stopReason: "cancelled" })
    }
  }

  async disposeSession(s: SessionState): Promise<void> {
    if (s.activeTurn) this.finalizeTurn(s, s.activeTurn, { stopReason: "cancelled" })
    const proc = s.proc
    const sessionId = s.acpSessionId
    s.proc = undefined
    s.acpSessionId = undefined
    if (proc) {
      try {
        if (sessionId) await proc.closeSession(sessionId)
      } catch {}
      await proc.dispose().catch(() => undefined)
    }
    this.sessions.delete(s.sessionID)
  }

  async disposeAll(): Promise<void> {
    this.disposed = true
    for (const s of [...this.sessions.values()]) await this.disposeSession(s)
  }
}
