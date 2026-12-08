import os from "node:os"
import path from "node:path"
import { fileURLToPath } from "node:url"

export type PermissionRule = {
  action: string
  resource: string
  effect: "allow" | "deny" | "ask"
}

export type ExternalDirectoryTarget = {
  directory: string
  resource: string
  save?: string
}

export type ResolvedFileResource = {
  absolute: string
  resource: string
  isExternal: boolean
  externalDirectory?: ExternalDirectoryTarget
}

export const PATH_ACTIONS = new Set(["external_directory", "read", "edit"])

const SENSITIVE_ENV_EXCEPTIONS = new Set([".env.example", ".env.sample", ".env.template"])

/**
 * Mirror OpenCode V2's `PermissionPolicy.ignoresCase` rules across local,
 * macOS, Windows, and UNC path resources.
 */
export function ignoresCaseForAction(
  action: string,
  resource?: string,
  platform: NodeJS.Platform = process.platform,
): boolean {
  if (!PATH_ACTIONS.has(action)) return platform === "win32"
  if (resource !== undefined && /^(?:[A-Za-z]:[\\/]|\/\/|\\\\)/.test(resource)) return true
  return platform === "darwin" || platform === "win32"
}

/**
 * Mirror OpenCode's `Wildcard.match` semantics (slash normalization, dotAll,
 * optional trailing arguments on patterns ending with `" *"`).
 */
export function wildcardMatch(value: string, pattern: string, ignoreCase = process.platform === "win32"): boolean {
  const normalizedValue = value.replaceAll("\\", "/")
  let regexSource = pattern
    .replaceAll("\\", "/")
    .replace(/[.+^${}()|[\]\\]/g, "\\$&")
    .replace(/\*/g, ".*")
    .replace(/\?/g, ".")
  if (regexSource.endsWith(" .*")) {
    regexSource = `${regexSource.slice(0, -3)}( .*)?`
  }
  return new RegExp(`^${regexSource}$`, ignoreCase ? "si" : "s").test(normalizedValue)
}

export function hasWildcardChars(value: string): boolean {
  return /[*?]/.test(value)
}

export function isFilesystemRoot(normalizedPath: string): boolean {
  return (
    normalizedPath === "/" ||
    /^[A-Za-z]:\/?$/.test(normalizedPath) ||
    /^\/\/[^/]+\/[^/]+\/?$/.test(normalizedPath)
  )
}

function parseUncPath(rawSlashPath: string): { server: string; share: string; subPath: string } | undefined {
  const match = /^\/\/([^/]+)\/([^/]+)(\/.*)?$/.exec(rawSlashPath)
  if (!match) return undefined
  return {
    server: match[1]!,
    share: match[2]!,
    subPath: match[3] ?? "/",
  }
}

function finalizeUncPath(server: string, share: string, subPath: string): string {
  const normSub = path.posix.normalize(subPath || "/")
  const trimmedSub = normSub.length > 1 ? normSub.replace(/\/+$/, "") : normSub
  return trimmedSub === "/" ? `//${server}/${share}` : `//${server}/${share}${trimmedSub}`
}

/**
 * Normalize ACP file paths across POSIX, Windows, file:// URL, `~/`, and UNC
 * formats, stripping leading `/` before Windows drive letters and resolving
 * relative paths against `cwd`.
 */
export function normalizePermissionPath(
  rawPath: string,
  cwd?: string,
  homeDir: string = os.homedir(),
): string {
  let p = String(rawPath ?? "").trim()
  if (!p) return ""

  if (/^file:\/\//i.test(p)) {
    try {
      const url = new URL(p)
      const isWinFileUrl =
        (url.hostname !== "" && url.hostname.toLowerCase() !== "localhost") ||
        /^\/[A-Za-z]:(?:\/|$)/.test(url.pathname)
      p = fileURLToPath(url, { windows: isWinFileUrl })
    } catch {
      return ""
    }
  }

  p = p.replace(/^\/([A-Za-z]:[\\/])/, "$1")

  const normalizedHome = homeDir ? homeDir.trim() : ""
  if (p === "~") {
    if (normalizedHome) p = normalizedHome
  } else if (p.startsWith("~/") || p.startsWith("~\\")) {
    if (normalizedHome) {
      const rest = p.slice(2)
      const homeIsWin = /^[A-Za-z]:(?:[\\/]|$)|^\\\\|^\/\//.test(normalizedHome)
      p = homeIsWin ? path.win32.join(normalizedHome, rest) : path.posix.join(normalizedHome, rest)
    }
  }

  const slashCandidate = p.replaceAll("\\", "/")
  const directUnc = parseUncPath(slashCandidate)
  if (directUnc) {
    return finalizeUncPath(directUnc.server, directUnc.share, directUnc.subPath)
  }

  const normalizedCwd = cwd ? normalizePermissionPath(cwd, undefined, homeDir) : ""
  const hasWinDrive = /^[A-Za-z]:(?:[\\/]|$)/.test(p)
  const isPosixRooted = p.startsWith("/") && !hasWinDrive
  const uncCwd = normalizedCwd ? parseUncPath(normalizedCwd) : undefined
  const isWinCwd = normalizedCwd !== "" && (/^[A-Za-z]:(?:[\\/]|$)/.test(normalizedCwd) || uncCwd !== undefined)
  const isWin = hasWinDrive || (!isPosixRooted && isWinCwd)

  if (isPosixRooted) {
    p = path.posix.normalize(p)
  } else if (hasWinDrive) {
    p = path.win32.normalize(p)
  } else if (normalizedCwd) {
    if (uncCwd) {
      const resolvedSub = path.posix.resolve(uncCwd.subPath, slashCandidate)
      return finalizeUncPath(uncCwd.server, uncCwd.share, resolvedSub)
    }
    p = isWin ? path.win32.resolve(normalizedCwd, p) : path.posix.resolve(normalizedCwd, p)
  } else {
    p = isWin ? path.win32.normalize(p) : path.posix.normalize(p)
  }

  p = p.replaceAll("\\", "/")
  p = p.replace(/^([a-z]):/, (_, drive: string) => `${drive.toUpperCase()}:`)
  if (p.length > 1 && p.endsWith("/") && !/^[A-Za-z]:\/$/.test(p)) {
    p = p.replace(/\/+$/, "")
  }
  return p
}

export function isPathInside(
  filePath: string,
  rootDir: string,
  options?: { homeDir?: string; platform?: NodeJS.Platform },
): boolean {
  const file = normalizePermissionPath(filePath, undefined, options?.homeDir)
  const root = normalizePermissionPath(rootDir, undefined, options?.homeDir)
  if (!file || !root) return false

  const platform = options?.platform ?? process.platform
  const ignoreCase =
    platform === "win32" ||
    platform === "darwin" ||
    /^[A-Za-z]:(?:\/|$)|^\/\//.test(file) ||
    /^[A-Za-z]:(?:\/|$)|^\/\//.test(root)
  const fileCmp = ignoreCase ? file.toLowerCase() : file
  const rootCmp = ignoreCase ? root.toLowerCase() : root

  if (rootCmp === "/") return fileCmp.startsWith("/")
  if (/^[A-Za-z]:\/$/.test(rootCmp)) return fileCmp.startsWith(rootCmp)
  return fileCmp === rootCmp || fileCmp.startsWith(`${rootCmp}/`)
}

function parentDirectory(normalizedPath: string): string {
  if (isFilesystemRoot(normalizedPath)) return normalizedPath
  const lastSlash = normalizedPath.lastIndexOf("/")
  if (lastSlash <= 0) return "/"
  const parent = normalizedPath.slice(0, lastSlash)
  if (/^[A-Za-z]:$/.test(parent)) return `${parent}/`
  return parent
}

/**
 * Mirror OpenCode V2's `FileAccess.resolve`: internal files use workspace-relative
 * forward-slash resources, while external files keep absolute resources and produce
 * a separate `external_directory` boundary authorization.
 */
export function resolveWorkspaceResource(
  rawPath: string,
  cwd: string,
  options?: { kind?: "file" | "directory"; homeDir?: string; platform?: NodeJS.Platform },
): ResolvedFileResource | undefined {
  const absolute = normalizePermissionPath(rawPath, cwd, options?.homeDir)
  if (!absolute) return undefined

  const wsRoot = cwd ? normalizePermissionPath(cwd, undefined, options?.homeDir) : ""
  if (wsRoot && isPathInside(absolute, wsRoot, options)) {
    let resource: string
    if (absolute.length === wsRoot.length) {
      resource = "."
    } else if (wsRoot === "/" || /^[A-Za-z]:\/$/.test(wsRoot)) {
      resource = absolute.slice(wsRoot.length) || "."
    } else {
      resource = absolute.slice(wsRoot.length + 1) || "."
    }
    return { absolute, resource, isExternal: false }
  }

  const directory = options?.kind === "directory" ? absolute : parentDirectory(absolute)
  let externalResource: string
  let save: string | undefined
  if (isFilesystemRoot(directory)) {
    if (options?.kind === "directory") {
      externalResource = directory === "/" ? "/*" : directory.endsWith("/") ? `${directory}*` : `${directory}/*`
      save = undefined
    } else {
      externalResource = absolute
      save = hasWildcardChars(absolute) ? undefined : absolute
    }
  } else {
    const glob = `${directory}/*`
    externalResource = glob
    save = hasWildcardChars(directory) ? undefined : glob
  }

  return {
    absolute,
    resource: absolute,
    isExternal: true,
    externalDirectory: {
      directory,
      resource: externalResource,
      ...(save ? { save } : {}),
    },
  }
}

export function isSensitiveFilePath(normalizedPath: string): boolean {
  const base = (normalizedPath.split("/").pop() ?? "").toLowerCase()
  if (!base) return false
  if (SENSITIVE_ENV_EXCEPTIONS.has(base)) return false
  return base === ".env" || base.startsWith(".env.")
}

const MOVE_PATH_KEYS = [
  "source",
  "Source",
  "src",
  "oldPath",
  "old_path",
  "from",
  "From",
  "destination",
  "Destination",
  "dest",
  "dst",
  "newPath",
  "new_path",
  "to",
  "To",
  "Path",
  "path",
  "TargetFile",
  "target_file",
  "AbsolutePath",
] as const

const SEARCH_PATH_KEYS = [
  "SearchPath",
  "search_path",
  "DirectoryPath",
  "directory_path",
  "directory",
  "Directory",
  "dir",
  "path",
  "Path",
  "AbsolutePath",
] as const

const FILE_PATH_KEYS = [
  "Path",
  "path",
  "TargetFile",
  "target_file",
  "AbsolutePath",
  "filePath",
  "file_path",
  "FilePath",
  "DirectoryPath",
  "directory_path",
] as const

function pushRawInputKeys(rawInput: any, keys: readonly string[], out: string[]): void {
  if (!rawInput || typeof rawInput !== "object") return
  for (const key of keys) {
    const value = rawInput[key]
    if (typeof value === "string" && value.trim()) {
      out.push(value.trim())
    }
  }
}

export function extractRawPaths(toolCall: any, kind: string): string[] {
  const out: string[] = []
  const locations = toolCall?.locations
  if (Array.isArray(locations)) {
    for (const loc of locations) {
      if (typeof loc?.path === "string" && loc.path.trim()) {
        out.push(loc.path.trim())
      }
    }
  }

  const rawInput = toolCall?.rawInput
  if (kind === "move") {
    if (out.length < 2) {
      pushRawInputKeys(rawInput, MOVE_PATH_KEYS, out)
    }
  } else if (kind === "search") {
    if (out.length === 0) {
      pushRawInputKeys(rawInput, SEARCH_PATH_KEYS, out)
    }
  } else if (kind === "read" || kind === "edit" || kind === "delete") {
    if (out.length === 0) {
      pushRawInputKeys(rawInput, FILE_PATH_KEYS, out)
    }
  }

  return [...new Set(out)]
}

export function normalizeFetchUrl(rawUrl: string): string | undefined {
  const trimmed = rawUrl.trim()
  if (!/^https?:\/\//i.test(trimmed)) return undefined
  const withoutHash = trimmed.split("#")[0] ?? ""
  if (!withoutHash) return undefined
  try {
    const parsed = new URL(withoutHash)
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return undefined
    return withoutHash
  } catch {
    return undefined
  }
}

export function extractFetchUrl(toolCall: any, title: string): string | undefined {
  const rawInput = toolCall?.rawInput
  const candidates: unknown[] = [rawInput?.url, rawInput?.Url, rawInput?.URL, rawInput?.uri]
  if (Array.isArray(toolCall?.locations)) {
    for (const loc of toolCall.locations) {
      candidates.push(loc?.path)
    }
  }
  candidates.push(title)
  for (const candidate of candidates) {
    if (typeof candidate !== "string") continue
    const normalized = normalizeFetchUrl(candidate)
    if (normalized) return normalized
  }
  return undefined
}

export function buildSiteSavePatterns(url: string): string[] | undefined {
  const clean = (url.trim().split("#")[0] ?? "").trim()
  if (!clean) return undefined
  if (/^https?:\/\/[^/\\?#]*@/i.test(clean)) {
    return hasWildcardChars(clean) ? undefined : [clean]
  }
  const origin = /^https?:\/\/[^/\\?#@\s*?]+(?=[/\\?#]|$)/i.exec(clean)?.[0]
  if (origin) {
    const patterns = [origin, `${origin}/*`]
    if (clean.startsWith(`${origin}?`)) {
      patterns.push(`${origin}?*`)
    }
    return patterns.some((p) => wildcardMatch(clean, p, true)) ? patterns : undefined
  }
  return hasWildcardChars(clean) ? undefined : [clean]
}
