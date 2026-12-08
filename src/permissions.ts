import {
  buildSiteSavePatterns,
  extractFetchUrl,
  extractRawPaths,
  hasWildcardChars,
  ignoresCaseForAction,
  isPathInside,
  isSensitiveFilePath,
  normalizePermissionPath,
  resolveWorkspaceResource,
  wildcardMatch,
  type ExternalDirectoryTarget,
  type PermissionRule,
  type ResolvedFileResource,
} from "./permissions-path.ts"
import { analyzeShellCommand, type AnalyzedShellCommand } from "./permissions-shell.ts"

export {
  analyzeShellCommand,
  buildSiteSavePatterns,
  ignoresCaseForAction,
  isPathInside,
  isSensitiveFilePath,
  normalizePermissionPath,
  resolveWorkspaceResource,
  wildcardMatch,
  type AnalyzedShellCommand,
  type PermissionRule,
  type ResolvedFileResource,
}

export type PermissionAssertion = {
  action: string
  resources: string[]
  save?: string[]
  metadata?: Record<string, unknown>
}

export type PermissionPlan = {
  kind: string
  title: string
  command?: string
  immediateDenyReason?: string
  inputSummary?: Record<string, unknown>
  requests: PermissionAssertion[]
}

const KNOWN_ACP_KINDS = new Set([
  "read",
  "edit",
  "delete",
  "move",
  "search",
  "execute",
  "fetch",
  "think",
  "switch_mode",
])

const TOOL_NAME_TO_KIND: Record<string, string> = {
  write_file: "edit",
  edit_file: "edit",
  write_to_file: "edit",
  create_file: "edit",
  patch_file: "edit",
  multi_edit: "edit",
  replace_file_content: "edit",
  multi_replace_file_content: "edit",
  apply_patch: "edit",
  delete_file: "delete",
  remove_file: "delete",
  move_file: "move",
  rename_file: "move",
  run_command: "execute",
  send_command_input: "execute",
  command_status: "execute",
  read_file: "read",
  view_file: "read",
  view_file_outline: "read",
  view_code_item: "read",
  list_dir: "read",
  grep_search: "search",
  find_by_name: "search",
  search_web: "search",
  fetch_url: "fetch",
  read_url_content: "fetch",
  open_browser_url: "fetch",
  read_browser_page: "fetch",
}

const FILESYSTEM_SEARCH_TOOLS = new Set(["grep_search", "find_by_name", "glob", "grep", "list_files"])

const OMITTED_INPUT_KEYS = new Set([
  "CodeContent",
  "ReplacementContent",
  "ReplacementChunks",
  "content",
  "newString",
  "oldString",
  "patchText",
  "diff",
])

export function isUniversalPattern(pattern: string): boolean {
  return /^\*+(?: \*)?$/.test(pattern)
}

/**
 * Evaluate OpenCode V2 permission rules in last-match-wins order using
 * action-appropriate case sensitivity.
 */
export function evaluateRules(
  rules: readonly PermissionRule[],
  action: string,
  resource: string,
  platform: NodeJS.Platform = process.platform,
): "allow" | "deny" | "ask" {
  const actionIgnoreCase = platform === "win32"
  const resourceIgnoreCase = ignoresCaseForAction(action, resource, platform)
  for (let i = rules.length - 1; i >= 0; i--) {
    const rule = rules[i]
    if (!rule) continue
    if (
      wildcardMatch(action, rule.action, actionIgnoreCase) &&
      wildcardMatch(resource, rule.resource, resourceIgnoreCase)
    ) {
      return rule.effect
    }
  }
  return "ask"
}

/**
 * Sound check for whether any resource of `action` can evaluate to `deny`
 * under OpenCode V2's `PermissionPolicy.reachableEffects`.
 */
export function hasActionDeny(
  rules: readonly PermissionRule[],
  action: string,
  platform: NodeJS.Platform = process.platform,
): boolean {
  const actionIgnoreCase = platform === "win32"
  const reachable = new Set<"allow" | "deny" | "ask">(["ask"])
  for (const rule of rules) {
    if (!rule || !wildcardMatch(action, rule.action, actionIgnoreCase)) continue
    if (isUniversalPattern(rule.resource)) {
      reachable.clear()
      reachable.add(rule.effect)
      continue
    }
    reachable.add(rule.effect)
  }
  return reachable.has("deny")
}

export function normalizeToolKind(toolCall: any): string {
  const rawKind = typeof toolCall?.kind === "string" ? toolCall.kind.trim().toLowerCase() : ""
  if (KNOWN_ACP_KINDS.has(rawKind)) return rawKind

  const rawName = typeof toolCall?.name === "string" ? toolCall.name.trim().toLowerCase() : ""
  if (rawName && TOOL_NAME_TO_KIND[rawName]) return TOOL_NAME_TO_KIND[rawName]!
  if (rawName) return rawName

  return rawKind || "tool"
}

export function desiredAcpModeForAgent(agent: string | undefined): "plan" | "default" {
  return typeof agent === "string" && agent.trim().toLowerCase() === "plan" ? "plan" : "default"
}

const DENIAL_TAGS = new Set(["Permission.DeclinedError", "Permission.CorrectedError", "Permission.BlockedError"])

/**
 * Classify expected OpenCode permission denials across direct Effect tagged errors,
 * Promise-adapter `Tool.Error` wrappers (`.error` / `.cause`), and FiberFailures.
 */
export function isExpectedPermissionDenial(err: unknown): boolean {
  const visited = new Set<unknown>()
  let cur: any = err
  for (let depth = 0; depth < 4 && cur !== undefined && cur !== null && !visited.has(cur); depth++) {
    visited.add(cur)
    const tag = String(cur?._tag ?? cur?.name ?? "")
    if (DENIAL_TAGS.has(tag)) return true
    const message = typeof cur?.message === "string" ? cur.message : ""
    if (/declined|denied|blocked|rejected/i.test(message)) return true
    if (/Permission\.(?:DeclinedError|CorrectedError|BlockedError)/.test(String(cur))) return true
    cur = cur?.error ?? cur?.cause
  }
  return false
}

function summarizeToolInput(rawInput: unknown): Record<string, unknown> | undefined {
  if (!rawInput || typeof rawInput !== "object" || Array.isArray(rawInput)) return undefined
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(rawInput as Record<string, unknown>)) {
    if (OMITTED_INPUT_KEYS.has(key)) continue
    if (typeof value === "string") {
      out[key] = value.length > 300 ? `${value.slice(0, 297)}...` : value
    } else if (typeof value === "number" || typeof value === "boolean") {
      out[key] = value
    }
  }
  return Object.keys(out).length > 0 ? out : undefined
}

function buildExternalDirectoryAssertion(resolved: readonly ResolvedFileResource[]): PermissionAssertion | undefined {
  const deduped: ExternalDirectoryTarget[] = []
  const seen = new Set<string>()
  for (const item of resolved) {
    const ext = item.externalDirectory
    if (!ext || seen.has(ext.resource)) continue
    seen.add(ext.resource)
    deduped.push(ext)
  }
  if (deduped.length === 0) return undefined
  const resources = deduped.map((d) => d.resource)
  const save = deduped.every((d) => d.save !== undefined) ? [...new Set(deduped.map((d) => d.save!))] : undefined
  return {
    action: "external_directory",
    resources,
    ...(save && save.length > 0 ? { save } : {}),
  }
}

function resolvePaths(
  rawPaths: readonly string[],
  cwd: string,
  options?: { kind?: "file" | "directory"; homeDir?: string; platform?: NodeJS.Platform },
): ResolvedFileResource[] {
  return rawPaths
    .map((p) => resolveWorkspaceResource(p, cwd, options))
    .filter((r): r is ResolvedFileResource => r !== undefined)
}

/**
 * Translate an ACP `session/request_permission` toolCall into sequential
 * OpenCode V2 native permission assertions (`external_directory`, `read`, `edit`,
 * `shell`, `grep`, `glob`, `webfetch`, `websearch`).
 */
export function buildPermissionPlan(
  toolCall: any,
  cwd: string,
  options?: {
    agent?: string
    liveRules?: readonly PermissionRule[]
    homeDir?: string
    platform?: NodeJS.Platform
  },
): PermissionPlan {
  const title = String(toolCall?.title ?? toolCall?.name ?? "Antigravity tool")
  const kind = normalizeToolKind(toolCall)
  const rawInput = toolCall?.rawInput
  const inputSummary = summarizeToolInput(rawInput)
  const rawCmd =
    typeof rawInput?.CommandLine === "string"
      ? rawInput.CommandLine
      : typeof rawInput?.command === "string"
        ? rawInput.command
        : undefined
  const command = rawCmd?.trim() || undefined
  const homeDir = options?.homeDir
  const platform = options?.platform

  if (kind === "switch_mode") {
    if (desiredAcpModeForAgent(options?.agent) === "plan") {
      return {
        kind,
        title,
        ...(inputSummary ? { inputSummary } : {}),
        immediateDenyReason: "Cannot switch ACP mode while OpenCode is on the plan agent.",
        requests: [],
      }
    }
    const targetMode =
      rawInput?.mode ?? rawInput?.modeId ?? rawInput?.targetMode ?? rawInput?.Mode ?? rawInput?.ModeId
    const resource = typeof targetMode === "string" && targetMode.trim() ? targetMode.trim() : title
    return {
      kind,
      title,
      ...(inputSummary ? { inputSummary } : {}),
      requests: [{ action: "antigravity.switch_mode", resources: [resource] }],
    }
  }

  if (kind === "execute") {
    if (!command) {
      return {
        kind,
        title,
        ...(inputSummary ? { inputSummary } : {}),
        requests: [{ action: "shell", resources: [title] }],
      }
    }
    const analyzed = analyzeShellCommand(command, { platform, homeDir })
    if (analyzed.opaque) {
      if (options?.liveRules && hasActionDeny(options.liveRules, "shell", platform)) {
        return {
          kind,
          title,
          command,
          ...(inputSummary ? { inputSummary } : {}),
          immediateDenyReason: `Cannot verify opaque shell command against configured shell deny rules: ${analyzed.reason}`,
          requests: [],
        }
      }
      const baseEffect = options?.liveRules ? evaluateRules(options.liveRules, "shell", command, platform) : "ask"
      const shellResource = baseEffect === "ask" ? `[unparsed] ${command}` : command
      return {
        kind,
        title,
        command,
        ...(inputSummary ? { inputSummary } : {}),
        requests: [
          { action: "external_directory", resources: ["*"] },
          { action: "shell", resources: [shellResource], metadata: { reason: analyzed.reason } },
        ],
      }
    }

    const dirResolved = resolvePaths(analyzed.directories, cwd, { kind: "directory", homeDir, platform })
    const extReq = buildExternalDirectoryAssertion(dirResolved)
    const shellReq: PermissionAssertion = {
      action: "shell",
      resources: analyzed.resources,
      ...(analyzed.save && analyzed.save.length > 0 ? { save: analyzed.save } : {}),
    }
    return {
      kind,
      title,
      command,
      ...(inputSummary ? { inputSummary } : {}),
      requests: extReq ? [extReq, shellReq] : [shellReq],
    }
  }

  const rawPaths = extractRawPaths(toolCall, kind)

  if (kind === "read" || kind === "edit") {
    const resolved = resolvePaths(rawPaths, cwd, { homeDir, platform })
    const extReq = buildExternalDirectoryAssertion(resolved)
    const resources = resolved.length > 0 ? [...new Set(resolved.map((r) => r.resource))] : [title]
    const canSave =
      resolved.length > 0 && !resolved.some((r) => isSensitiveFilePath(r.absolute) || hasWildcardChars(r.resource))
    const req: PermissionAssertion = {
      action: kind,
      resources,
      ...(canSave ? { save: ["*"] } : {}),
    }
    return {
      kind,
      title,
      ...(inputSummary ? { inputSummary } : {}),
      requests: extReq ? [extReq, req] : [req],
    }
  }

  if (kind === "delete") {
    const resolved = resolvePaths(rawPaths, cwd, { kind: "file", homeDir, platform })
    const extReq = buildExternalDirectoryAssertion(resolved)
    const resources = resolved.length > 0 ? [...new Set(resolved.map((r) => r.resource))] : [title]
    const req: PermissionAssertion = { action: "edit", resources }
    return {
      kind,
      title,
      ...(inputSummary ? { inputSummary } : {}),
      requests: extReq ? [extReq, req] : [req],
    }
  }

  if (kind === "move") {
    const resolved = resolvePaths(rawPaths, cwd, { homeDir, platform })
    const extReq = buildExternalDirectoryAssertion(resolved)
    const resources = resolved.length > 0 ? [...new Set(resolved.map((r) => r.resource))] : [title]
    const canSave =
      resolved.length > 0 &&
      resolved.every((r) => !r.isExternal && !isSensitiveFilePath(r.absolute) && !hasWildcardChars(r.resource))
    const req: PermissionAssertion = {
      action: "edit",
      resources,
      ...(canSave ? { save: resources } : {}),
    }
    return {
      kind,
      title,
      ...(inputSummary ? { inputSummary } : {}),
      requests: extReq ? [extReq, req] : [req],
    }
  }

  if (kind === "fetch") {
    const url = extractFetchUrl(toolCall, title)
    const resolved = resolvePaths(rawPaths, cwd, { homeDir, platform })
    const resources = url ? [url] : resolved.length > 0 ? [...new Set(resolved.map((r) => r.resource))] : [title]
    const save = url ? buildSiteSavePatterns(url) : undefined
    return {
      kind,
      title,
      ...(inputSummary ? { inputSummary } : {}),
      requests: [{ action: "webfetch", resources, ...(save && save.length > 0 ? { save } : {}) }],
    }
  }

  if (kind === "search") {
    const rawName = typeof toolCall?.name === "string" ? toolCall.name.trim().toLowerCase() : ""
    const isFilesystemSearch = FILESYSTEM_SEARCH_TOOLS.has(rawName) || rawPaths.length > 0
    if (isFilesystemSearch) {
      const resolved = resolvePaths(rawPaths, cwd, { kind: "directory", homeDir, platform })
      const extReq = buildExternalDirectoryAssertion(resolved)
      const action = rawName === "find_by_name" || rawName === "glob" ? "glob" : "grep"
      const rawPattern = rawInput?.Query ?? rawInput?.query ?? rawInput?.Pattern ?? rawInput?.pattern
      const pattern = typeof rawPattern === "string" && rawPattern.trim() ? rawPattern.trim() : undefined
      const resources = pattern
        ? [pattern]
        : resolved.length > 0
          ? [...new Set(resolved.map((r) => r.resource))]
          : [title]
      const req: PermissionAssertion = { action, resources, save: ["*"] }
      return {
        kind,
        title,
        ...(inputSummary ? { inputSummary } : {}),
        requests: extReq ? [extReq, req] : [req],
      }
    }
    const rawQuery = rawInput?.query ?? rawInput?.Query
    const query = typeof rawQuery === "string" && rawQuery.trim() ? rawQuery.trim() : title
    return {
      kind,
      title,
      ...(inputSummary ? { inputSummary } : {}),
      requests: [{ action: "websearch", resources: [query], save: ["*"] }],
    }
  }

  const resolved = resolvePaths(rawPaths, cwd, { homeDir, platform })
  const safeKind = kind.replace(/[^a-z0-9._-]/gi, "_") || "tool"
  const resources = resolved.length > 0 ? [...new Set(resolved.map((r) => r.resource))] : [command ?? title]
  return {
    kind,
    title,
    ...(command ? { command } : {}),
    ...(inputSummary ? { inputSummary } : {}),
    requests: [{ action: `antigravity.${safeKind}`, resources }],
  }
}
