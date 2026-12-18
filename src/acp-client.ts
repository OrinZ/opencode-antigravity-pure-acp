import { spawn, spawnSync, type ChildProcessWithoutNullStreams } from "node:child_process"
import { StringDecoder } from "node:string_decoder"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"

export const ACP_PROVIDER_ID = "antigravity-acp"
export const DEFAULT_CONTEXT_LIMIT = 1_048_576
export const DEFAULT_OUTPUT_LIMIT = 65_536
const CLAUDE_FALLBACK_CONTEXT_LIMIT = 1_000_000

const OAUTH_COLLIDING_ENV_KEYS = [
  "GEMINI_API_KEY",
  "GOOGLE_API_KEY",
  "GOOGLE_APPLICATION_CREDENTIALS",
]

export function resolveAgyBinary(env: NodeJS.ProcessEnv = process.env): string {
  const override = env.AGY_BIN?.trim()
  if (override) return override

  const names = process.platform === "win32" ? ["agy.exe", "agy.cmd", "agy"] : ["agy"]
  for (const dir of (env.PATH ?? "").split(path.delimiter).filter(Boolean)) {
    for (const name of names) {
      const candidate = path.join(dir, name)
      try {
        const st = fs.statSync(candidate)
        if (st.isFile()) return candidate
      } catch {}
    }
  }

  const local = env.LOCALAPPDATA
  const home = env.HOME || env.USERPROFILE || os.homedir()
  const fallbacks = process.platform === "win32"
    ? [
        local ? path.join(local, "agy", "bin", "agy.exe") : "",
        local ? path.join(local, "Programs", "Antigravity", "bin", "agy.exe") : "",
        home ? path.join(home, ".local", "bin", "agy.exe") : "",
      ]
    : [
        path.join(home, ".local", "bin", "agy"),
        "/opt/homebrew/bin/agy",
        "/usr/local/bin/agy",
        "/usr/bin/agy",
      ]
  for (const candidate of fallbacks) {
    if (!candidate) continue
    try {
      const st = fs.statSync(candidate)
      if (st.isFile()) return candidate
    } catch {}
  }
  return process.platform === "win32" ? "agy.exe" : "agy"
}

export function buildAgySpawnEnv(source: NodeJS.ProcessEnv = process.env): Record<string, string | undefined> {
  const env: Record<string, string | undefined> = { ...source }
  const doomed = new Set(OAUTH_COLLIDING_ENV_KEYS.map((k) => k.toLowerCase()))
  for (const key of Object.keys(env)) {
    if (doomed.has(key.toLowerCase())) delete env[key]
  }
  return env
}

type Pending = {
  resolve: (value: any) => void
  reject: (error: any) => void
  timer?: NodeJS.Timeout
  cleanup?: () => void
}

export type AcpTextResourceContents = {
  uri: string
  mimeType?: string
  text: string
}

export type AcpBlobResourceContents = {
  uri: string
  mimeType?: string
  blob: string
}

export type AcpContentBlock =
  | { type: "text"; text: string }
  | { type: "image"; data: string; mimeType: string }
  | { type: "resource"; resource: AcpTextResourceContents | AcpBlobResourceContents }
  | {
      type: "resource_link"
      uri: string
      name: string
      mimeType?: string
      title?: string
      description?: string
      size?: number
    }

export type AcpModelVariant = {
  id: string
  acpModelId: string
}

export type AcpDiscoveredModel = {
  id: string
  name: string
  family: string
  defaultAcpModelId: string
  variants: AcpModelVariant[]
  contextLimit?: number
}

export type ProbeableAcpProcess = {
  onUpdate?: (params: any) => void
  setModel: (sessionId: string, modelId: string) => Promise<any>
}

export type ProbeContextLimitsOptions = {
  initialSize?: number
  settleMs?: number
  timeoutMs?: number
}

type AcpProcessOptions = {
  cwd: string
  binaryPath?: string
  dangerouslySkipPermissions?: boolean
  spawnArgs?: string[]
}

export class AcpProcess {
  readonly proc: ChildProcessWithoutNullStreams
  readonly binary: string
  readonly cwd: string

  private nextId = 1
  private pending = new Map<number, Pending>()
  private wirePending = new Map<number, { promise: Promise<void>; resolve: () => void }>()
  private buffer = ""
  private decoder = new StringDecoder("utf8")
  private stderrDecoder = new StringDecoder("utf8")
  private stderrLines: string[] = []
  private closed = false
  private activeSessionId?: string

  onUpdate?: (params: any) => void
  onServerRequest?: (msg: any) => void
  onAbortRequest?: () => void
  onExit?: (code: number | null, signal: string | null) => void

  constructor(options: AcpProcessOptions) {
    const args = options.spawnArgs ? [...options.spawnArgs] : ["acp", "--stdio", "--process-per-session"]
    if (!options.spawnArgs && options.dangerouslySkipPermissions) args.push("--dangerously-skip-permissions")

    this.binary = options.binaryPath ?? resolveAgyBinary()
    this.cwd = options.cwd
    this.proc = spawn(this.binary, args, {
      cwd: options.cwd,
      stdio: ["pipe", "pipe", "pipe"],
      env: buildAgySpawnEnv(),
      shell: false,
      windowsHide: true,
      detached: process.platform !== "win32",
    })

    this.proc.stdout.on("data", (chunk: Buffer) => {
      this.buffer += this.decoder.write(chunk)
      if (this.buffer.length > 16 * 1024 * 1024) this.buffer = ""
      let index: number
      while ((index = this.buffer.indexOf("\n")) >= 0) {
        const line = this.buffer.slice(0, index).trim()
        this.buffer = this.buffer.slice(index + 1)
        if (!line) continue
        this.handleLine(line)
      }
    })
    this.proc.stdout.on("error", () => {})

    this.proc.stderr.on("data", (chunk: Buffer) => {
      const text = this.stderrDecoder.write(chunk)
      for (const line of text.split(/\r?\n/)) {
        if (!line) continue
        this.stderrLines.push(line)
        if (this.stderrLines.length > 200) this.stderrLines.shift()
      }
    })
    this.proc.stderr.on("error", () => {})

    this.proc.stdin.on("error", (err) => {
      this.rejectAll(err)
    })

    this.proc.on("exit", (code, signal) => {
      this.closed = true
      this.rejectAll(new Error(`agy acp exited (code ${code}, signal ${signal})`))
      try { this.onExit?.(code, signal) } catch {}
    })
    this.proc.on("error", (err) => {
      this.rejectAll(err)
    })
  }

  get isClosed(): boolean {
    return this.closed || this.proc.exitCode !== null || this.proc.signalCode !== null
  }

  get stderrText(): string {
    return this.stderrLines.join("\n")
  }

  private handleLine(line: string): void {
    if (this.closed) return
    let msg: any
    try {
      msg = JSON.parse(line)
    } catch {
      return
    }
    if (!msg || typeof msg !== "object") return

    // Any server-to-client JSON-RPC request must be answered. Unhandled requests
    // leave `session/prompt` waiting forever.
    if (msg.id !== undefined && msg.method !== undefined) {
      try {
        if (this.onServerRequest) this.onServerRequest(msg)
        else this.replyError(msg.id, -32601, `Method not found: ${msg.method}`)
      } catch (err) {
        this.replyError(msg.id, -32601, `Method not found: ${msg.method}`)
      }
      return
    }

    if (msg.id !== undefined && ("result" in msg || "error" in msg)) {
      const numId = Number(msg.id)
      this.settleWirePending(numId)
      const pending = this.pending.get(numId)
      if (!pending) return
      this.pending.delete(numId)
      pending.cleanup?.()
      if (pending.timer) clearTimeout(pending.timer)
      if (msg.error) {
        const err = new Error(String(msg.error.message ?? "ACP error")) as any
        err.code = msg.error.code
        err.data = msg.error.data
        pending.reject(err)
      } else {
        pending.resolve(msg.result)
      }
      return
    }

    if (msg.method === "session/update") {
      try { this.onUpdate?.(msg.params) } catch {}
      return
    }
  }

  private settleWirePending(id: number): void {
    const entry = this.wirePending.get(id)
    if (!entry) return
    this.wirePending.delete(id)
    entry.resolve()
  }

  async waitForIdle(timeoutMs = 3_000): Promise<boolean> {
    if (this.wirePending.size === 0 || this.isClosed) return true
    const promises = [...this.wirePending.values()].map((entry) => entry.promise)
    if (timeoutMs <= 0) {
      await Promise.all(promises)
      return true
    }
    let timer: NodeJS.Timeout | undefined
    try {
      return await Promise.race([
        Promise.all(promises).then(() => true),
        new Promise<boolean>((resolve) => {
          timer = setTimeout(() => resolve(false), timeoutMs)
          timer.unref?.()
        }),
      ])
    } finally {
      if (timer) clearTimeout(timer)
    }
  }

  private write(payload: any, onWriteError?: (err: Error) => void): boolean {
    if (
      this.closed ||
      this.proc.stdin.destroyed ||
      this.proc.stdin.writableEnded ||
      !this.proc.stdin.writable
    ) {
      return false
    }
    try {
      const line = JSON.stringify(payload) + "\n"
      // Node's Writable.write() returns false on highWaterMark (>16 KB) backpressure,
      // not write failure. The payload is still buffered and flushed to agy stdin.
      this.proc.stdin.write(line, "utf8", (err) => {
        if (err && onWriteError) onWriteError(err)
      })
      return true
    } catch {
      return false
    }
  }

  replyResult(id: string | number, result: any): void {
    this.write({ jsonrpc: "2.0", id, result })
  }

  replyError(id: string | number, code: number, message: string): void {
    this.write({ jsonrpc: "2.0", id, error: { code, message } })
  }

  request(
    method: string,
    params: any,
    timeoutMs = 30_000,
    signal?: AbortSignal,
    trackWire = false,
  ): Promise<any> {
    if (this.isClosed) return Promise.reject(new Error("ACP process is closed"))
    const id = this.nextId++
    return new Promise<any>((resolve, reject) => {
      const pending: Pending = { resolve, reject }
      if (timeoutMs > 0) {
        pending.timer = setTimeout(() => {
          this.settleWirePending(id)
          this.pending.delete(id)
          pending.cleanup?.()
          reject(new Error(`ACP request ${method} timed out after ${timeoutMs}ms`))
        }, timeoutMs)
        pending.timer.unref?.()
      }
      if (signal) {
        const onAbort = () => {
          // Cancel pending permission card first so agy does not wait forever.
          try { this.onAbortRequest?.() } catch {}
          if (this.activeSessionId) this.notify("session/cancel", { sessionId: this.activeSessionId })
          this.pending.delete(id)
          pending.cleanup?.()
          if (pending.timer) clearTimeout(pending.timer)
          const err = new Error("ACP request aborted") as any
          err.name = "AbortError"
          reject(err)
        }
        if (signal.aborted) {
          onAbort()
          return
        }
        signal.addEventListener("abort", onAbort, { once: true })
        pending.cleanup = () => signal.removeEventListener("abort", onAbort)
      }
      if (trackWire) {
        let resolveWire!: () => void
        const promise = new Promise<void>((res) => {
          resolveWire = res
        })
        this.wirePending.set(id, { promise, resolve: resolveWire })
      }
      this.pending.set(id, pending)
      const onWriteError = (err: Error) => {
        this.settleWirePending(id)
        const entry = this.pending.get(id)
        if (!entry) return
        this.pending.delete(id)
        entry.cleanup?.()
        if (entry.timer) clearTimeout(entry.timer)
        entry.reject(err)
      }
      if (!this.write({ jsonrpc: "2.0", id, method, params }, onWriteError)) {
        this.settleWirePending(id)
        this.pending.delete(id)
        pending.cleanup?.()
        if (pending.timer) clearTimeout(pending.timer)
        reject(new Error("Failed to write to agy acp stdin"))
      }
    })
  }

  notify(method: string, params: any): void {
    this.write({ jsonrpc: "2.0", method, params })
  }

  setActiveSession(sessionId: string | undefined): void {
    this.activeSessionId = sessionId
  }

  initialize(): Promise<any> {
    return this.request(
      "initialize",
      {
        protocolVersion: 1,
        clientCapabilities: {
          fs: { readTextFile: false, writeTextFile: false },
          terminal: false,
          elicitation: { form: {} },
        },
        clientInfo: { name: "opencode-antigravity-pure-acp", version: "0.1.0" },
      },
      15_000,
    )
  }

  authenticate(methodId = "oauth-personal"): Promise<any> {
    return this.request("authenticate", { methodId }, 15_000).catch((err: any) => {
      const message = String(err?.message ?? "")
      if (/already (authenticated|logged in|signed in)/i.test(message)) return undefined
      throw err
    })
  }

  newSession(cwd: string): Promise<any> {
    return this.request("session/new", { cwd, mcpServers: [] }, 30_000)
  }

  resumeSession(sessionId: string, cwd: string): Promise<any> {
    return this.request("session/resume", { sessionId, cwd, mcpServers: [] }, 20_000)
  }

  setModel(sessionId: string, modelId: string): Promise<any> {
    return this.request("session/set_model", { sessionId, modelId }, 10_000)
  }

  setMode(sessionId: string, modeId: string): Promise<any> {
    return this.request("session/set_mode", { sessionId, modeId }, 10_000)
  }

  setConfigOption(sessionId: string, configId: string, value: string): Promise<any> {
    return this.request("session/set_config_option", { sessionId, configId, value }, 10_000)
  }

  prompt(sessionId: string, prompt: AcpContentBlock[], signal?: AbortSignal): Promise<any> {
    this.setActiveSession(sessionId)
    return this.request("session/prompt", { sessionId, prompt }, 0, signal, true)
  }

  closeSession(sessionId: string): Promise<any> {
    return this.request("session/close", { sessionId }, 5_000).catch(() => undefined)
  }

  private rejectAll(error: any): void {
    for (const id of [...this.wirePending.keys()]) {
      this.settleWirePending(id)
    }
    for (const [id, pending] of [...this.pending.entries()]) {
      this.pending.delete(id)
      pending.cleanup?.()
      if (pending.timer) clearTimeout(pending.timer)
      pending.reject(error)
    }
  }

  private signalProcess(signal: "SIGTERM" | "SIGKILL"): void {
    const pid = this.proc.pid
    if (!pid) return
    if (process.platform === "win32") {
      try {
        spawnSync("taskkill", ["/PID", String(pid), "/T", "/F"], { stdio: "ignore", windowsHide: true })
      } catch {}
      return
    }
    try {
      this.proc.kill(signal === "SIGKILL" ? "SIGKILL" : "SIGTERM")
    } catch {}
  }

  killImmediate(): void {
    if (this.closed) return
    this.closed = true
    this.rejectAll(new Error("ACP process halted"))
    this.signalProcess("SIGTERM")
    const timer = setTimeout(() => this.signalProcess("SIGKILL"), 500)
    timer.unref?.()
    this.proc.once("exit", () => clearTimeout(timer))
  }

  async dispose(): Promise<void> {
    if (this.isClosed) {
      this.closed = true
      this.rejectAll(new Error("ACP process disposed"))
      return
    }
    this.closed = true
    this.rejectAll(new Error("ACP process disposed"))
    try { this.proc.stdin.end() } catch {}
    this.signalProcess("SIGTERM")
    await new Promise<void>((resolve) => {
      let done = false
      const finish = () => {
        if (done) return
        done = true
        clearTimeout(timer)
        resolve()
      }
      const timer = setTimeout(() => {
        this.signalProcess("SIGKILL")
        finish()
      }, 1500)
      timer.unref?.()
      this.proc.once("exit", finish)
      this.proc.once("close", finish)
    })
  }
}

function parseNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined
}

function extractRawContextLimit(raw: any): number | undefined {
  const limit = parseNumber(raw?.contextLimit ?? raw?.contextWindow ?? raw?.maxContextTokens)
  return limit !== undefined && limit > 0 ? limit : undefined
}

export function buildModelCatalog(sessionInfo: any): AcpDiscoveredModel[] {
  const available: Array<any> = sessionInfo?.models?.availableModels ?? []
  const options: Array<any> = sessionInfo?.configOptions ?? []
  const modelOption = options.find((o) => o?.id === "model")
  const baseIds: string[] = (modelOption?.options ?? [])
    .map((o: any) => String(o?.value ?? ""))
    .filter((v: string) => v.length > 0)
  if (baseIds.length === 0) {
    for (const m of available) {
      const id = String(m.modelId ?? "")
      const base = id.replace(/-(low|medium|high|xhigh|max)$/i, "")
      if (base && !baseIds.includes(base)) baseIds.push(base)
    }
  }

  const known = new Map<string, { id: string; name: string; raw: any }>()
  for (const m of available) {
    const id = String(m.modelId ?? "")
    if (!id) continue
    known.set(id, { id, name: String(m.name ?? id), raw: m })
  }

  const catalog: AcpDiscoveredModel[] = []
  for (const base of baseIds) {
    const variants: AcpModelVariant[] = []
    for (const [id] of known) {
      if (id !== base && !id.startsWith(`${base}-`)) continue
      const belongsToLongerBase = baseIds.some(
        (other) => other !== base && other.length > base.length && (id === other || id.startsWith(`${other}-`)),
      )
      if (belongsToLongerBase) continue
      const suffix = id === base ? "" : id.slice(base.length + 1)
      if (!suffix || suffix.toLowerCase() === "default") continue
      variants.push({ id: suffix, acpModelId: id })
    }
    variants.sort((a, b) => {
      const order = ["low", "medium", "high", "xhigh", "max"]
      const ai = order.indexOf(a.id)
      const bi = order.indexOf(b.id)
      return (ai >= 0 ? ai : order.length) - (bi >= 0 ? bi : order.length)
    })
    const optionEntry = (modelOption?.options ?? []).find((o: any) => o?.value === base)
    const optionLabel = optionEntry?.name
    const defaultAcpModelId =
      variants.find((v) => v.id === "high")?.acpModelId ??
      variants.find((v) => v.id === "medium")?.acpModelId ??
      variants[0]?.acpModelId ??
      base
    const rawLimit =
      extractRawContextLimit(optionEntry) ??
      extractRawContextLimit(known.get(defaultAcpModelId)?.raw) ??
      extractRawContextLimit(known.get(base)?.raw)
    catalog.push({
      id: base,
      name: String(optionLabel ?? known.get(base)?.name ?? base),
      family: base,
      defaultAcpModelId,
      variants,
      ...(rawLimit !== undefined ? { contextLimit: rawLimit } : {}),
    })
  }
  return catalog
}

export function fallbackCatalog(): AcpDiscoveredModel[] {
  const families = [
    ["gemini-4-neon", "Gemini 4 Neon", ["low", "medium", "high", "xhigh"]],
    ["gemini-4-carbon", "Gemini 4 Carbon", ["low", "medium", "high"]],
    ["gemini-4-hydrogen", "Gemini 4 Hydrogen", ["low", "medium", "high", "xhigh"]],
    ["claude-opus-5-5", "Claude Opus 5.5", ["low", "medium", "high"]],
    ["claude-sonnet-5-5", "Claude Sonnet 5.5", ["low", "medium", "high"]],
  ] as const
  return families.map(([id, name, levels]) => ({
    id,
    name,
    family: id,
    defaultAcpModelId: `${id}-high`,
    variants: levels.map((level) => ({ id: level, acpModelId: `${id}-${level}` })),
    contextLimit: id.startsWith("claude-") ? CLAUDE_FALLBACK_CONTEXT_LIMIT : DEFAULT_CONTEXT_LIMIT,
  }))
}

/** Probe per-model context window sizes via session/set_model usage_update notifications. */
export async function probeCatalogContextLimits(
  proc: ProbeableAcpProcess,
  sessionId: string,
  currentModelId: string | undefined,
  catalog: AcpDiscoveredModel[],
  options: ProbeContextLimitsOptions = {},
): Promise<AcpDiscoveredModel[]> {
  if (!sessionId || catalog.length === 0) return catalog

  const settleMs = options.settleMs ?? 80
  const timeoutMs = options.timeoutMs ?? 600
  let currentSize =
    options.initialSize !== undefined && Number.isFinite(options.initialSize) && options.initialSize > 0
      ? options.initialSize
      : undefined
  let stepSawCommands = false
  let stepSawUsage = false
  let stepNotify: (() => void) | undefined

  const prevOnUpdate = proc.onUpdate
  proc.onUpdate = (params: any) => {
    try {
      prevOnUpdate?.(params)
    } catch {}
    const update = params?.update ?? params ?? {}
    const kind = String(update.sessionUpdate ?? update.session_update ?? "")
    if (kind === "available_commands_update") {
      stepSawCommands = true
      stepNotify?.()
    } else if (kind === "usage_update") {
      const size = parseNumber(update.size)
      if (size !== undefined && size > 0) currentSize = size
      stepSawUsage = true
      stepNotify?.()
    }
  }

  const waitForStepUpdate = (): Promise<void> => {
    if (stepSawCommands && stepSawUsage) return Promise.resolve()
    return new Promise<void>((resolve) => {
      let resolved = false
      let settleTimer: NodeJS.Timeout | undefined
      let hardTimer: NodeJS.Timeout | undefined

      const done = () => {
        if (resolved) return
        resolved = true
        stepNotify = undefined
        if (settleTimer) clearTimeout(settleTimer)
        if (hardTimer) clearTimeout(hardTimer)
        resolve()
      }

      const check = () => {
        if (stepSawCommands && stepSawUsage) {
          done()
          return
        }
        if ((stepSawCommands || stepSawUsage) && !settleTimer) {
          settleTimer = setTimeout(done, settleMs)
        }
      }

      hardTimer = setTimeout(done, timeoutMs)
      stepNotify = check
      check()
    })
  }

  try {
    if (currentSize === undefined) {
      await waitForStepUpdate()
    }
    if (currentSize !== undefined && currentModelId) {
      for (const m of catalog) {
        if (m.defaultAcpModelId === currentModelId || m.variants.some((v) => v.acpModelId === currentModelId)) {
          if (m.contextLimit === undefined) m.contextLimit = currentSize
        }
      }
    }

    let activeAcpModelId = currentModelId
    for (const m of catalog) {
      if (m.contextLimit !== undefined && m.contextLimit > 0) continue
      if (m.defaultAcpModelId === activeAcpModelId) {
        if (currentSize !== undefined) m.contextLimit = currentSize
        continue
      }
      stepSawCommands = false
      stepSawUsage = false
      try {
        await proc.setModel(sessionId, m.defaultAcpModelId)
      } catch {
        continue
      }
      activeAcpModelId = m.defaultAcpModelId
      await waitForStepUpdate()
      if (currentSize !== undefined) m.contextLimit = currentSize
    }
  } finally {
    proc.onUpdate = prevOnUpdate
  }

  return catalog
}

export async function discoverCatalog(cwd: string): Promise<AcpDiscoveredModel[]> {
  const proc = new AcpProcess({ cwd })
  try {
    let initialSize: number | undefined
    proc.onUpdate = (params: any) => {
      const update = params?.update ?? params ?? {}
      const kind = String(update.sessionUpdate ?? update.session_update ?? "")
      if (kind === "usage_update") {
        const size = parseNumber(update.size)
        if (size !== undefined && size > 0) initialSize = size
      }
    }
    await proc.initialize()
    await proc.authenticate()
    const info = await proc.newSession(cwd)
    const sessionId = String(info?.sessionId ?? "")
    const catalog = buildModelCatalog(info)
    if (sessionId && catalog.length > 0) {
      await probeCatalogContextLimits(proc, sessionId, info?.models?.currentModelId, catalog, { initialSize })
    }
    if (sessionId) await proc.closeSession(sessionId)
    return catalog
  } finally {
    await proc.dispose()
  }
}

export function isAbortError(err: any): boolean {
  return err?.name === "AbortError" || /aborted/i.test(String(err?.message ?? ""))
}

export function asNumber(value: unknown): number | undefined {
  return parseNumber(value)
}
