import os from "node:os"
import { hasWildcardChars, wildcardMatch } from "./permissions-path.ts"

export type AnalyzedShellCommand =
  | { opaque: true; reason: string; rawCommand: string }
  | {
      opaque: false
      rawCommand: string
      resources: string[]
      directories: string[]
      save?: string[]
    }

type ShellSegment = {
  text: string
  tokens: string[]
}

const CWD_COMMANDS = new Set(["cd", "chdir", "pushd", "set-location", "push-location"])

const UNSAVEABLE_COMMANDS = new Set([
  // Shells & arbitrary execution wrappers
  "sh",
  "bash",
  "zsh",
  "fish",
  "dash",
  "ash",
  "ksh",
  "csh",
  "tcsh",
  "cmd",
  "powershell",
  "pwsh",
  "eval",
  "exec",
  "source",
  ".",
  "invoke-expression",
  "iex",
  "invoke-command",
  "icm",
  "xargs",
  "env",
  "sudo",
  "su",
  "doas",
  "runas",
  "start-process",
  "saps",
  "start",
  "nohup",
  "timeout",
  "watch",
  "npx",
  "bunx",
  "find",
  // Destructive / mutating filesystem, permission, registry, service, and process tools
  "rm",
  "rmdir",
  "unlink",
  "shred",
  "del",
  "erase",
  "rd",
  "remove-item",
  "ri",
  "clear-content",
  "clc",
  "mv",
  "move",
  "move-item",
  "mi",
  "ren",
  "rename-item",
  "rni",
  "cp",
  "copy",
  "copy-item",
  "cpi",
  "new-item",
  "ni",
  "set-content",
  "sc",
  "add-content",
  "ac",
  "out-file",
  "tee",
  "chmod",
  "chown",
  "chgrp",
  "icacls",
  "takeown",
  "attrib",
  "kill",
  "killall",
  "pkill",
  "stop-process",
  "spps",
  "taskkill",
  "dd",
  "mkfs",
  "format",
  "fdisk",
  "diskpart",
  "shutdown",
  "reboot",
  "halt",
  "reg",
  "net",
  "netsh",
  "schtasks",
])

const MULTI_WORD_CLI_TOOLS = new Set([
  "git",
  "npm",
  "pnpm",
  "yarn",
  "bun",
  "cargo",
  "go",
  "gh",
  "bd",
  "docker",
  "kubectl",
  "terraform",
])

const SCRIPT_RUNNER_TOOLS = new Set(["npm", "pnpm", "yarn", "bun"])

const SAFE_2WORD_SUBCOMMANDS = new Set([
  "git status",
  "git diff",
  "git log",
  "git show",
  "git rev-parse",
  "git ls-files",
  "git blame",
  "git merge-base",
  "git describe",
  "git shortlog",
  "npm test",
  "npm ls",
  "npm outdated",
  "npm view",
  "npm why",
  "pnpm test",
  "pnpm ls",
  "pnpm outdated",
  "pnpm view",
  "pnpm why",
  "yarn test",
  "yarn info",
  "yarn why",
  "bun test",
  "cargo check",
  "cargo test",
  "cargo clippy",
  "cargo doc",
  "cargo metadata",
  "cargo tree",
  "go test",
  "go vet",
  "go list",
  "go version",
  "go doc",
  "go env",
  "gh status",
  "bd list",
  "bd show",
  "bd ready",
  "bd status",
  "bd stats",
  "bd blocked",
  "bd search",
  "docker ps",
  "docker images",
  "docker logs",
  "docker inspect",
  "docker version",
  "kubectl get",
  "kubectl describe",
  "kubectl logs",
  "kubectl explain",
  "kubectl version",
  "terraform validate",
  "terraform plan",
  "terraform show",
  "terraform output",
  "terraform version",
])

const SAFE_3WORD_SUBCOMMANDS = new Set([
  "gh pr view",
  "gh pr list",
  "gh pr diff",
  "gh pr checks",
  "gh pr status",
  "gh issue view",
  "gh issue list",
  "gh issue status",
  "gh repo view",
  "gh repo list",
  "gh run view",
  "gh run list",
  "gh workflow list",
  "gh workflow view",
  "gh auth status",
  "docker compose ps",
  "docker compose logs",
  "docker compose config",
  "kubectl config current-context",
  "terraform workspace list",
  "terraform workspace show",
])

const SAFE_ARITY1_COMMANDS = new Set([
  "ls",
  "dir",
  "head",
  "tail",
  "pwd",
  "which",
  "where",
  "whoami",
  "hostname",
  "uname",
  "date",
  "echo",
  "printf",
  "grep",
  "egrep",
  "fgrep",
  "rg",
  "fd",
  "wc",
  "uniq",
  "diff",
  "cut",
  "tr",
  "tree",
  "file",
  "stat",
  "du",
  "df",
  "ps",
  "true",
  "false",
  "vitest",
  "jest",
  "mocha",
  "pytest",
  "mypy",
  "flake8",
  "get-childitem",
  "gci",
  "get-location",
  "gl",
  "get-process",
  "gps",
  "get-item",
  "gi",
  "get-itemproperty",
  "gp",
  "get-date",
  "get-filehash",
  "select-string",
  "sls",
  "select-object",
  "select",
  "where-object",
  "sort-object",
  "measure-object",
  "measure",
  "format-table",
  "ft",
  "format-list",
  "fl",
  "test-path",
  "resolve-path",
  "split-path",
  "join-path",
  "out-string",
  "write-output",
])

function normalizeHead(rawHead: string): { head: string; hasPathSep: boolean } {
  const hasPathSep = rawHead.includes("/") || rawHead.includes("\\") || rawHead.startsWith(".")
  const baseHead = rawHead.split(/[\\/]/).pop() ?? rawHead
  const head = baseHead.toLowerCase().replace(/\.(?:exe|cmd|bat|ps1)$/i, "")
  return { head, hasPathSep }
}

function isEnvAssignment(token: string): boolean {
  return /^[A-Za-z_][A-Za-z0-9_]*=/.test(token)
}

function hasSuspiciousBackslashHead(rawHead: string, platform: NodeJS.Platform): boolean {
  if (!rawHead.includes("\\")) return false
  if (platform !== "win32") return true
  if (rawHead.startsWith("\\\\")) return false
  return !/^(?:[A-Za-z]:\\|\.{1,2}\\|\S+\.(?:exe|cmd|bat|ps1|mjs|cjs|js|ts|py|sh))$/i.test(rawHead)
}

function extractCwdDirectories(tokens: readonly string[], head: string, homeDir: string): string[] {
  const dirs: string[] = []
  let endOfFlags = false
  let expectPathValue = false

  for (const tok of tokens.slice(1)) {
    if (expectPathValue) {
      if (tok) dirs.push(tok)
      expectPathValue = false
      continue
    }
    if (!endOfFlags && tok === "--") {
      endOfFlags = true
      continue
    }
    if (!endOfFlags) {
      const pathFlagWithValue = /^-(?:path|literalpath|lp|p):(.+)$/i.exec(tok)
      if (pathFlagWithValue?.[1]) {
        dirs.push(pathFlagWithValue[1])
        continue
      }
      if (/^-(?:path|literalpath|lp|p):?$/i.test(tok)) {
        expectPathValue = true
        continue
      }
      if (tok.startsWith("-")) continue
    }
    if (tok) dirs.push(tok)
  }

  if (dirs.length === 0 && (head === "cd" || head === "chdir" || head === "set-location") && homeDir) {
    dirs.push(homeDir)
  }
  return dirs
}

function hasUnsafeGitFlag(tokens: readonly string[]): boolean {
  for (let i = 1; i < tokens.length; i++) {
    const tok = tokens[i]!
    if (
      tok === "-c" ||
      tok.startsWith("-c") ||
      tok === "--config-env" ||
      tok.startsWith("--config-env=") ||
      tok === "--exec-path" ||
      tok.startsWith("--exec-path=") ||
      tok === "--output" ||
      tok.startsWith("--output=") ||
      tok === "-o"
    ) {
      return true
    }
  }
  return false
}

function deriveMultiWordSavePattern(
  segment: string,
  tokens: readonly string[],
  head: string,
  hasPathSep: boolean,
): string | undefined {
  if (tokens.length < 2 || tokens[1]!.startsWith("-")) return undefined
  if (head === "git" && hasUnsafeGitFlag(tokens)) return undefined

  const sub1 = tokens[1]!.toLowerCase()
  const sub2 = tokens[2]?.toLowerCase()
  let arity: number | undefined

  if (sub2 && SAFE_3WORD_SUBCOMMANDS.has(`${head} ${sub1} ${sub2}`)) {
    arity = 3
  } else if (
    sub1 === "run" &&
    SCRIPT_RUNNER_TOOLS.has(head) &&
    tokens[2] &&
    !tokens[2].startsWith("-") &&
    /^[A-Za-z0-9._:@/-]+$/.test(tokens[2]) &&
    !hasWildcardChars(tokens[2])
  ) {
    arity = 3
  } else if (SAFE_2WORD_SUBCOMMANDS.has(`${head} ${sub1}`)) {
    arity = 2
  }

  if (arity === undefined || tokens.length < arity) return undefined
  if (hasPathSep) return hasWildcardChars(segment) ? undefined : segment

  const headValid = /^[A-Za-z0-9._@+-]+$/.test(tokens[0]!)
  const subsValid = tokens
    .slice(1, arity)
    .every((t) => !t.startsWith("-") && /^[A-Za-z0-9._:@/+-]+$/.test(t) && !hasWildcardChars(t))
  if (!headValid || !subsValid) return undefined

  const candidate = `${tokens.slice(0, arity).join(" ")} *`
  return wildcardMatch(segment, candidate) ? candidate : undefined
}

function deriveSegmentSavePattern(segment: string, tokens: readonly string[]): string | undefined {
  if (tokens.length === 0) return undefined
  const rawHead = tokens[0]!
  if (isEnvAssignment(rawHead)) return undefined

  const { head, hasPathSep } = normalizeHead(rawHead)
  if (UNSAVEABLE_COMMANDS.has(head)) return undefined

  if (MULTI_WORD_CLI_TOOLS.has(head)) {
    return deriveMultiWordSavePattern(segment, tokens, head, hasPathSep)
  }

  if (!hasPathSep && SAFE_ARITY1_COMMANDS.has(head) && /^[A-Za-z0-9._@+-]+$/.test(rawHead)) {
    const candidate = `${rawHead} *`
    if (wildcardMatch(segment, candidate)) return candidate
  }

  return hasWildcardChars(segment) ? undefined : segment
}

/**
 * Split simple shell chains (`&&`, `||`, `;`, `|`), extract `cd`/`Set-Location`
 * directories for `external_directory` gating, and fail closed on dynamic or
 * compound-redirect shell syntax.
 */
export function analyzeShellCommand(
  command: string,
  options?: { platform?: NodeJS.Platform; homeDir?: string },
): AnalyzedShellCommand {
  const trimmed = command.trim()
  if (!trimmed) return { opaque: true, reason: "Empty command", rawCommand: "" }

  const platform = options?.platform ?? process.platform
  const homeDir = options?.homeDir ?? os.homedir()
  const opaqueResult = (reason: string): AnalyzedShellCommand => ({
    opaque: true,
    reason,
    rawCommand: trimmed,
  })

  if (/[\r\n]/.test(trimmed)) return opaqueResult("Multi-line shell command")

  let quote: "" | "'" | '"' = ""
  let segStart = 0
  let tokens: string[] = []
  let curToken = ""
  let inToken = false
  const segments: ShellSegment[] = []

  const flushToken = () => {
    if (inToken) {
      tokens.push(curToken)
      curToken = ""
      inToken = false
    }
  }

  const flushSegment = (endIdx: number): boolean => {
    flushToken()
    const segText = trimmed.slice(segStart, endIdx).trim()
    if (!segText || tokens.length === 0) return false
    segments.push({ text: segText, tokens })
    tokens = []
    return true
  }

  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i]!
    const next = trimmed[i + 1] ?? ""

    if (quote === "'") {
      if (ch === "'") {
        quote = ""
      } else {
        curToken += ch
      }
      continue
    }

    if (quote === '"') {
      if (ch === "$" || ch === "`") {
        return opaqueResult("Variable or command substitution inside double quotes")
      }
      if (ch === "\\" && (next === '"' || next === "\\" || next === "$" || next === "`")) {
        return opaqueResult("Escaped character inside double quotes")
      }
      if (ch === '"') {
        quote = ""
      } else {
        curToken += ch
      }
      continue
    }

    if (
      ch === "$" ||
      ch === "`" ||
      ch === ">" ||
      ch === "<" ||
      ch === "(" ||
      ch === ")" ||
      ch === "{" ||
      ch === "}"
    ) {
      return opaqueResult(`Unsupported shell operator or expansion: ${ch}`)
    }

    if (ch === "\\" && (next === "" || `"';|&><$\`(){}`.includes(next) || next === " " || next === "\t")) {
      return opaqueResult("Backslash escape near shell metacharacter or whitespace")
    }

    if (ch === "&") {
      if (next === "&") {
        if (!flushSegment(i)) return opaqueResult("Empty command segment before &&")
        i++
        segStart = i + 1
        continue
      }
      return opaqueResult("Background or call operator &")
    }

    if (ch === "|") {
      if (!flushSegment(i)) return opaqueResult("Empty command segment before |")
      if (next === "|") i++
      segStart = i + 1
      continue
    }

    if (ch === ";") {
      if (!flushSegment(i)) return opaqueResult("Empty command segment before ;")
      segStart = i + 1
      continue
    }

    if (ch === "'" || ch === '"') {
      quote = ch
      inToken = true
      continue
    }

    if (ch === " " || ch === "\t") {
      flushToken()
      continue
    }

    inToken = true
    curToken += ch
  }

  if (quote !== "") return opaqueResult("Unterminated shell quote")
  if (!flushSegment(trimmed.length) || segments.length === 0) {
    return opaqueResult("Empty trailing shell segment")
  }
  if (segments.some((s) => s.text.startsWith("["))) {
    return opaqueResult("PowerShell/expression syntax starting with [")
  }
  for (const seg of segments) {
    const rawHead = seg.tokens[0]
    if (rawHead && hasSuspiciousBackslashHead(rawHead, platform)) {
      return opaqueResult("Backslash escape in command name")
    }
  }

  const directories: string[] = []
  const nonCwdSegments: ShellSegment[] = []
  for (const seg of segments) {
    const rawHead = seg.tokens[0]!
    if (!isEnvAssignment(rawHead)) {
      const { head, hasPathSep } = normalizeHead(rawHead)
      if (!hasPathSep && CWD_COMMANDS.has(head)) {
        directories.push(...extractCwdDirectories(seg.tokens, head, homeDir))
        continue
      }
    }
    nonCwdSegments.push(seg)
  }

  if (nonCwdSegments.length === 0) {
    return { opaque: false, rawCommand: trimmed, resources: [trimmed], directories }
  }

  const resources = nonCwdSegments.map((s) => s.text)
  const rawSaves: string[] = []
  let allowSave = true

  for (const seg of nonCwdSegments) {
    const pattern = deriveSegmentSavePattern(seg.text, seg.tokens)
    if (!pattern) {
      allowSave = false
      break
    }
    rawSaves.push(pattern)
  }

  if (!allowSave || rawSaves.length === 0) {
    return { opaque: false, rawCommand: trimmed, resources, directories }
  }

  const dedupedSave = [...new Set(rawSaves)]
  const allMatch = resources.every((res) => dedupedSave.some((pat) => wildcardMatch(res, pat)))
  if (!allMatch) {
    return { opaque: false, rawCommand: trimmed, resources, directories }
  }

  return { opaque: false, rawCommand: trimmed, resources, directories, save: dedupedSave }
}
