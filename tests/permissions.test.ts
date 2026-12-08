import { describe, it } from "node:test"
import assert from "node:assert/strict"
import os from "node:os"
import path from "node:path"
import { pathToFileURL } from "node:url"
import {
  analyzeShellCommand,
  buildPermissionPlan,
  buildSiteSavePatterns,
  desiredAcpModeForAgent,
  evaluateRules,
  hasActionDeny,
  ignoresCaseForAction,
  isExpectedPermissionDenial,
  normalizePermissionPath,
  normalizeToolKind,
  resolveWorkspaceResource,
  wildcardMatch,
  type PermissionRule,
} from "../src/permissions.ts"

/**
 * Faithful mirror of OpenCode V2's `PermissionPolicy.fallback(configured, saved)`
 * and `evaluateAll` (`deny > ask > allow`) using per-action case sensitivity.
 */
function evaluateLikeOpenCode(
  configuredRules: readonly PermissionRule[],
  savedRules: readonly PermissionRule[],
  action: string,
  resources: readonly string[],
  platform: NodeJS.Platform = process.platform,
): "allow" | "deny" | "ask" {
  const effects = resources.map((res) => {
    const baseEffect = evaluateRules(configuredRules, action, res, platform)
    if (baseEffect !== "ask") return baseEffect
    return evaluateRules(savedRules, action, res, platform)
  })
  if (effects.includes("deny")) return "deny"
  if (effects.includes("ask")) return "ask"
  return "allow"
}

describe("wildcardMatch and ignoresCaseForAction", () => {
  it("matches OpenCode glob rules, backslash normalization, regex escaping, and trailing space-star", () => {
    assert.equal(wildcardMatch("C:\\Users\\test\\repo\\src\\a.ts", "C:/Users/test/repo/*", false), true)
    assert.equal(wildcardMatch("C:/USERS/test/repo/a.ts", "C:/Users/test/repo/*", true), true)
    assert.equal(wildcardMatch("C:/USERS/test/repo/a.ts", "C:/Users/test/repo/*", false), false)

    // Trailing " *" allows zero arguments as well as arguments.
    assert.equal(wildcardMatch("git status", "git status *", false), true)
    assert.equal(wildcardMatch("git status --short", "git status *", false), true)
    assert.equal(wildcardMatch("git statusx", "git status *", false), false)

    // Regex metacharacters in literal paths/commands are escaped.
    assert.equal(wildcardMatch("node (test)+[1].mjs", "node (test)+[1].mjs", false), true)
    assert.equal(wildcardMatch("node XtestY+Z1W.mjs", "node (test)+[1].mjs", false), false)

    // DotAll lets * cross newlines.
    assert.equal(wildcardMatch("git status --short\nrm -rf /", "git status *", false), true)
  })

  it("mirrors OpenCode V2 per-action case sensitivity across darwin, linux, and win32", () => {
    assert.equal(ignoresCaseForAction("edit", "src/App.ts", "darwin"), true)
    assert.equal(ignoresCaseForAction("read", "/etc/Hosts", "darwin"), true)
    assert.equal(ignoresCaseForAction("external_directory", "/Users/Test/*", "darwin"), true)
    assert.equal(ignoresCaseForAction("shell", "git status", "darwin"), false)

    assert.equal(ignoresCaseForAction("edit", "src/App.ts", "linux"), false)
    assert.equal(ignoresCaseForAction("edit", "C:/Users/Test/app.ts", "linux"), true)
    assert.equal(ignoresCaseForAction("read", "//server/share/a.ts", "linux"), true)
    assert.equal(ignoresCaseForAction("shell", "git status", "win32"), true)
  })
})

describe("normalizePermissionPath and resolveWorkspaceResource", () => {
  const home = "C:\\Users\\test"
  const posixHome = "/home/test"

  it("normalizes Windows /C:/ paths, backslashes, ~/ home expansion, UNC shares, file URLs, and roots", () => {
    assert.equal(
      normalizePermissionPath("/c:/Users/test/repo\\src/../README.md", undefined, home),
      "C:/Users/test/repo/README.md",
    )
    assert.equal(
      normalizePermissionPath("tmp-file.txt", "C:\\Users\\test\\repo", home),
      "C:/Users/test/repo/tmp-file.txt",
    )
    assert.equal(
      normalizePermissionPath("src/index.ts", "/workspace/app", posixHome),
      "/workspace/app/src/index.ts",
    )
    assert.equal(
      normalizePermissionPath("/var/log/app.log", "C:\\Users\\test\\repo", home),
      "/var/log/app.log",
    )

    // Home expansion runs BEFORE relative path resolution against cwd.
    assert.equal(
      normalizePermissionPath("~/secret.txt", "C:\\Users\\test\\repo", home),
      "C:/Users/test/secret.txt",
    )
    assert.equal(
      normalizePermissionPath("~\\secret.txt", "C:\\Users\\test\\repo", home),
      "C:/Users/test/secret.txt",
    )
    assert.equal(normalizePermissionPath("~", "C:\\Users\\test\\repo", home), "C:/Users/test")
    assert.equal(
      normalizePermissionPath("~/.opencode/plan/p.md", "/workspace/app", posixHome),
      "/home/test/.opencode/plan/p.md",
    )

    // UNC paths preserve //server/share without collapsing to /server/share or escaping share root.
    assert.equal(
      normalizePermissionPath("\\\\server\\share\\dir\\..\\file.txt", undefined, home),
      "//server/share/file.txt",
    )
    assert.equal(
      normalizePermissionPath("//server/share/a/../../etc/passwd", undefined, home),
      "//server/share/etc/passwd",
    )
    assert.equal(normalizePermissionPath("//server/share/", undefined, home), "//server/share")

    const winUrlPath = pathToFileURL("C:\\Users\\test\\repo\\package.json", { windows: true }).href
    assert.equal(normalizePermissionPath(winUrlPath, undefined, home), "C:/Users/test/repo/package.json")
    const posixUrlPath = pathToFileURL("/workspace/app/package.json", { windows: false }).href
    assert.equal(normalizePermissionPath(posixUrlPath, undefined, posixHome), "/workspace/app/package.json")
    const uncUrlPath = pathToFileURL("\\\\server\\share\\file.txt", { windows: true }).href
    assert.equal(normalizePermissionPath(uncUrlPath, undefined, home), "//server/share/file.txt")

    assert.equal(normalizePermissionPath("C:\\", undefined, home), "C:/")
    assert.equal(normalizePermissionPath("/", undefined, home), "/")
  })

  it("maps internal paths to workspace-relative resources and external paths to external_directory + absolute", () => {
    const cwd = "C:\\Users\\test\\repo"

    assert.deepEqual(
      resolveWorkspaceResource("/C:/Users/test/repo/src/index.ts", cwd, { homeDir: home, platform: "win32" }),
      {
        absolute: "C:/Users/test/repo/src/index.ts",
        resource: "src/index.ts",
        isExternal: false,
      },
    )
    assert.deepEqual(
      resolveWorkspaceResource(".", cwd, { kind: "directory", homeDir: home, platform: "win32" }),
      {
        absolute: "C:/Users/test/repo",
        resource: ".",
        isExternal: false,
      },
    )

    // Home-expanded path outside workspace triggers external_directory rather than cwd/~/secret.txt.
    assert.deepEqual(
      resolveWorkspaceResource("~/secret.txt", cwd, { homeDir: home, platform: "win32" }),
      {
        absolute: "C:/Users/test/secret.txt",
        resource: "C:/Users/test/secret.txt",
        isExternal: true,
        externalDirectory: {
          directory: "C:/Users/test",
          resource: "C:/Users/test/*",
          save: "C:/Users/test/*",
        },
      },
    )

    // Root children never widen to C:/* or /*.
    assert.deepEqual(
      resolveWorkspaceResource("C:/secret.txt", cwd, { homeDir: home, platform: "win32" }),
      {
        absolute: "C:/secret.txt",
        resource: "C:/secret.txt",
        isExternal: true,
        externalDirectory: {
          directory: "C:/",
          resource: "C:/secret.txt",
          save: "C:/secret.txt",
        },
      },
    )
    assert.deepEqual(
      resolveWorkspaceResource("/etc", "/workspace/app", { homeDir: posixHome, platform: "linux" }),
      {
        absolute: "/etc",
        resource: "/etc",
        isExternal: true,
        externalDirectory: {
          directory: "/",
          resource: "/etc",
          save: "/etc",
        },
      },
    )
    assert.deepEqual(
      resolveWorkspaceResource("/", "/workspace/app", { kind: "directory", homeDir: posixHome, platform: "linux" }),
      {
        absolute: "/",
        resource: "/",
        isExternal: true,
        externalDirectory: {
          directory: "/",
          resource: "/*",
        },
      },
    )
  })
})

describe("analyzeShellCommand and execute permissions", () => {
  it("produces allowlist-driven prefixes for safe commands, splits compound chains, and extracts cd directories", () => {
    assert.deepEqual(analyzeShellCommand("git status --short"), {
      opaque: false,
      rawCommand: "git status --short",
      resources: ["git status --short"],
      directories: [],
      save: ["git status *"],
    })

    assert.deepEqual(analyzeShellCommand("npm test"), {
      opaque: false,
      rawCommand: "npm test",
      resources: ["npm test"],
      directories: [],
      save: ["npm test *"],
    })

    assert.deepEqual(analyzeShellCommand("npm run typecheck"), {
      opaque: false,
      rawCommand: "npm run typecheck",
      resources: ["npm run typecheck"],
      directories: [],
      save: ["npm run typecheck *"],
    })

    assert.deepEqual(analyzeShellCommand("gh pr view 12"), {
      opaque: false,
      rawCommand: "gh pr view 12",
      resources: ["gh pr view 12"],
      directories: [],
      save: ["gh pr view *"],
    })

    assert.deepEqual(analyzeShellCommand("cargo test --lib && go test ./..."), {
      opaque: false,
      rawCommand: "cargo test --lib && go test ./...",
      resources: ["cargo test --lib", "go test ./..."],
      directories: [],
      save: ["cargo test *", "go test *"],
    })

    assert.deepEqual(analyzeShellCommand("Get-ChildItem src | Select-Object Name"), {
      opaque: false,
      rawCommand: "Get-ChildItem src | Select-Object Name",
      resources: ["Get-ChildItem src", "Select-Object Name"],
      directories: [],
      save: ["Get-ChildItem *", "Select-Object *"],
    })

    assert.deepEqual(analyzeShellCommand("cd /outside && git status"), {
      opaque: false,
      rawCommand: "cd /outside && git status",
      resources: ["git status"],
      directories: ["/outside"],
      save: ["git status *"],
    })
  })

  it("blocks shell prefix smuggling, dangerous arity-1 tools, flag-before-subcommand, env prefixes, and backslash escapes", () => {
    // find, rm, bash/pwsh, git flag smuggling, npm --prefix, FOO=bar all omit save.
    const unsaveable = [
      "rm -rf dist",
      "Remove-Item tmp.txt",
      "pwsh -c Get-Location",
      "bash -c 'echo hi'",
      "find . -name '*.ts'",
      "find . -delete",
      "git push --force",
      "git reset --hard",
      "git -C . push --force",
      "git -C ../repo status",
      "git -ccore.sshCommand=evil status",
      "git --exec-path=/tmp status",
      "git diff --output=/etc/passwd",
      "npm install left-pad",
      "npm --prefix . install evil",
      "npx cowsay hi",
      "FOO=bar rm -rf /",
      "FOO=bar git status",
      "custom-tool *.ts",
      "git status && rm -rf build",
    ]
    for (const cmd of unsaveable) {
      const analyzed = analyzeShellCommand(cmd)
      assert.equal(analyzed.opaque, false, `expected parsed non-opaque for: ${cmd}`)
      assert.equal(analyzed.save, undefined, `expected no save for: ${cmd}`)
    }

    // Backslash escape in command head fails closed on both POSIX and Windows.
    for (const platform of ["linux", "win32"] as const) {
      const escaped = analyzeShellCommand("r\\m -rf dist", { platform })
      assert.equal(escaped.opaque, true, `expected opaque r\\m on ${platform}`)
    }
    // Legitimate Windows relative script paths with extension remain parsed.
    const winScript = analyzeShellCommand("scripts\\deploy-local.mjs --dry-run", { platform: "win32" })
    assert.equal(winScript.opaque, false)

    // cat, sort, prettier, eslint, node use exact-only save (never wildcard prefix).
    const exactCases: Array<[string, string]> = [
      ["cat README.md", "cat .env"],
      ["sort -o out.txt in.txt", "sort -o /etc/passwd in.txt"],
      ["prettier --check .", "prettier --write ."],
      ["eslint src", "eslint --fix src"],
      ["node scripts/deploy-local.mjs --dry-run", "node -e 'process.exit(1)'"],
    ]
    for (const [cmd, differentCmd] of exactCases) {
      const analyzed = analyzeShellCommand(cmd)
      assert.equal(analyzed.opaque, false)
      assert.deepEqual(analyzed.save, [cmd])
      assert.equal(wildcardMatch(differentCmd, analyzed.save![0]!), false)
    }
  })

  it("fails closed on opaque syntax and matches OpenCode UnverifiableError / unparsed protection", () => {
    const opaqueCases = [
      "git status $(whoami)",
      "rm -rf / > /dev/null",
      "git status `id`",
      "git status; echo $HOME",
      "git status &",
      'echo "a $b"',
      "find . -exec rm -rf {} +",
      '[System.IO.File]::Delete("x")',
      'git status "unterminated',
      "git status\nrm -rf /",
    ]

    for (const cmd of opaqueCases) {
      const analyzed = analyzeShellCommand(cmd)
      assert.equal(analyzed.opaque, true, `expected opaque for: ${cmd}`)
    }

    const cwd = "/workspace/app"
    const denyRules: PermissionRule[] = [{ action: "shell", resource: "rm *", effect: "deny" }]
    const deniedPlan = buildPermissionPlan(
      { kind: "execute", name: "run_command", title: "rm", rawInput: { CommandLine: "rm -rf / > /dev/null" } },
      cwd,
      { agent: "build", liveRules: denyRules, platform: "linux" },
    )
    assert.ok(deniedPlan.immediateDenyReason)
    assert.deepEqual(deniedPlan.requests, [])

    // When base shell policy is ask (no deny), resource is prefixed to prevent saved-prefix smuggling.
    const askRules: PermissionRule[] = [{ action: "shell", resource: "*", effect: "ask" }]
    const savedGitStatus: PermissionRule[] = [{ action: "shell", resource: "git status *", effect: "allow" }]
    const smugglePlan = buildPermissionPlan(
      { kind: "execute", name: "run_command", title: "smuggle", rawInput: { CommandLine: "git status $(whoami)" } },
      cwd,
      { agent: "build", liveRules: askRules, platform: "linux" },
    )
    assert.equal(smugglePlan.immediateDenyReason, undefined)
    assert.equal(smugglePlan.requests.length, 2)
    assert.deepEqual(smugglePlan.requests[0], { action: "external_directory", resources: ["*"] })
    assert.equal(smugglePlan.requests[1]?.action, "shell")
    assert.equal(smugglePlan.requests[1]?.resources[0], "[unparsed] git status $(whoami)")
    assert.equal(smugglePlan.requests[1]?.save, undefined)
    assert.equal(
      evaluateLikeOpenCode(askRules, savedGitStatus, "shell", smugglePlan.requests[1]!.resources, "linux"),
      "ask",
    )

    // When base shell policy allows *, opaque command keeps raw resource and metadata.reason for ManagedPolicy.
    const allowRules: PermissionRule[] = [{ action: "*", resource: "*", effect: "allow" }]
    const allowPlan = buildPermissionPlan(
      { kind: "execute", name: "run_command", title: "redirect", rawInput: { CommandLine: "echo hi > out.txt" } },
      cwd,
      { agent: "build", liveRules: allowRules, platform: "linux" },
    )
    assert.equal(allowPlan.requests[1]?.resources[0], "echo hi > out.txt")
    assert.equal(typeof allowPlan.requests[1]?.metadata?.reason, "string")

    // cd /outside triggers external_directory before shell.
    const cdPlan = buildPermissionPlan(
      { kind: "execute", name: "run_command", title: "cd", rawInput: { CommandLine: "cd /outside && git status" } },
      cwd,
      { agent: "build", homeDir: "/home/test", platform: "linux" },
    )
    assert.deepEqual(cdPlan.requests, [
      { action: "external_directory", resources: ["/outside/*"], save: ["/outside/*"] },
      { action: "shell", resources: ["git status"], save: ["git status *"] },
    ])
  })
})

describe("buildPermissionPlan for file, fetch, search, switch_mode, and other tools", () => {
  const cwd = "C:\\Users\\test\\repo"
  const home = "C:\\Users\\test"

  it("uses native read/edit actions, protects .env files, and gates external files with external_directory", () => {
    const insideEdit = buildPermissionPlan(
      {
        kind: "edit",
        name: "write_file",
        title: "File src/index.ts",
        locations: [{ path: "/C:/Users/test/repo/src/index.ts" }],
        rawInput: { CodeContent: "const secret = 'huge body'" },
      },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(insideEdit.requests, [
      { action: "edit", resources: ["src/index.ts"], save: ["*"] },
    ])
    assert.equal(insideEdit.inputSummary, undefined)

    const outsideEdit = buildPermissionPlan(
      {
        kind: "edit",
        title: "File notes.txt",
        locations: [{ path: "C:\\Users\\test\\Desktop\\notes.txt" }],
      },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(outsideEdit.requests, [
      {
        action: "external_directory",
        resources: ["C:/Users/test/Desktop/*"],
        save: ["C:/Users/test/Desktop/*"],
      },
      {
        action: "edit",
        resources: ["C:/Users/test/Desktop/notes.txt"],
        save: ["*"],
      },
    ])

    const envRead = buildPermissionPlan(
      { kind: "read", title: "Read .env", locations: [{ path: "C:/Users/test/repo/.env" }] },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(envRead.requests, [{ action: "read", resources: [".env"] }])

    const envLocalEdit = buildPermissionPlan(
      { kind: "edit", title: "Edit .env.local", locations: [{ path: "C:/Users/test/repo/.env.local" }] },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(envLocalEdit.requests, [{ action: "edit", resources: [".env.local"] }])

    const envExampleRead = buildPermissionPlan(
      { kind: "read", title: "Read .env.example", locations: [{ path: "C:/Users/test/repo/.env.example" }] },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(envExampleRead.requests, [{ action: "read", resources: [".env.example"], save: ["*"] }])
  })

  it("handles delete, move, fetch, search, switch_mode, and kind=other tools", () => {
    const delPlan = buildPermissionPlan(
      { kind: "delete", title: "Delete file", locations: [{ path: "C:/Users/test/repo/tmp.txt" }] },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(delPlan.requests, [{ action: "edit", resources: ["tmp.txt"] }])

    // move_file extracts both source & destination even when locations has <= 1 path.
    const moveInside = buildPermissionPlan(
      {
        kind: "move",
        name: "move_file",
        title: "Move file",
        locations: [{ path: "C:/Users/test/repo/a.ts" }],
        rawInput: { destination: "b.ts" },
      },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(moveInside.requests, [{ action: "edit", resources: ["a.ts", "b.ts"], save: ["a.ts", "b.ts"] }])

    const moveOutside = buildPermissionPlan(
      {
        kind: "move",
        name: "move_file",
        title: "Move outside",
        rawInput: { source: "a.ts", destination: "C:/Users/test/other/b.ts" },
      },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(moveOutside.requests, [
      {
        action: "external_directory",
        resources: ["C:/Users/test/other/*"],
        save: ["C:/Users/test/other/*"],
      },
      { action: "edit", resources: ["a.ts", "C:/Users/test/other/b.ts"] },
    ])

    // fetch strips #fragment and handles bare-query URLs + credential URLs safely.
    const fetchPlan = buildPermissionPlan(
      {
        kind: "fetch",
        title: "Fetch docs",
        rawInput: { url: "https://antigravity.google/docs/cli/reference.md#top" },
      },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(fetchPlan.requests, [
      {
        action: "webfetch",
        resources: ["https://antigravity.google/docs/cli/reference.md"],
        save: ["https://antigravity.google", "https://antigravity.google/*"],
      },
    ])

    const queryUrlPatterns = buildSiteSavePatterns("https://example.com?a=1")
    assert.ok(queryUrlPatterns && queryUrlPatterns.some((p) => wildcardMatch("https://example.com?a=1", p, true)))
    assert.deepEqual(buildSiteSavePatterns("https://good.com@evil.com/p"), ["https://good.com@evil.com/p"])
    assert.equal(buildSiteSavePatterns("https://*.example.com/a"), undefined)
    assert.equal(buildSiteSavePatterns("ftp://example.com/*"), undefined)
    assert.deepEqual(buildSiteSavePatterns("ftp://example.com/a"), ["ftp://example.com/a"])

    // Filesystem search vs web search.
    const fsGrep = buildPermissionPlan(
      {
        kind: "search",
        name: "grep_search",
        title: "Grep external",
        rawInput: { SearchPath: "C:\\Users\\test\\notes", Query: "API_KEY" },
      },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(fsGrep.requests, [
      { action: "external_directory", resources: ["C:/Users/test/notes/*"], save: ["C:/Users/test/notes/*"] },
      { action: "grep", resources: ["API_KEY"], save: ["*"] },
    ])

    const fsGlob = buildPermissionPlan(
      {
        kind: "search",
        name: "find_by_name",
        title: "Find files",
        rawInput: { SearchPath: "src", Pattern: "*.ts" },
      },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(fsGlob.requests, [{ action: "glob", resources: ["*.ts"], save: ["*"] }])

    const webSearch = buildPermissionPlan(
      { kind: "search", name: "search_web", title: "Search Web", rawInput: { query: "ACP protocol" } },
      cwd,
      { homeDir: home, platform: "win32" },
    )
    assert.deepEqual(webSearch.requests, [{ action: "websearch", resources: ["ACP protocol"], save: ["*"] }])

    // switch_mode blocked in plan agent, allowed to ask in build.
    const switchInPlan = buildPermissionPlan(
      { kind: "switch_mode", title: "Switch to default", rawInput: { mode: "default" } },
      cwd,
      { agent: "plan" },
    )
    assert.ok(switchInPlan.immediateDenyReason)
    assert.deepEqual(switchInPlan.requests, [])

    const switchInBuild = buildPermissionPlan(
      { kind: "switch_mode", title: "Switch mode", rawInput: { mode: "accept-edits" } },
      cwd,
      { agent: "build" },
    )
    assert.deepEqual(switchInBuild.requests, [{ action: "antigravity.switch_mode", resources: ["accept-edits"] }])

    // kind: "other" preserves toolCall.name instead of collapsing into antigravity.other.
    assert.equal(normalizeToolKind({ kind: "other", name: "mcp_github_issue" }), "mcp_github_issue")
    const otherMcp = buildPermissionPlan(
      { kind: "other", name: "mcp_github_issue", title: "Create GitHub issue" },
      cwd,
    )
    assert.deepEqual(otherMcp.requests, [{ action: "antigravity.mcp_github_issue", resources: ["Create GitHub issue"] }])
  })
})

describe("OpenCode V2 native policy evaluation and error classification", () => {
  it("aligns seamlessly with built-in build, plan, explore, title, custom agents, and opencode.jsonc rules", () => {
    const defaultAgentRules: PermissionRule[] = [
      { action: "*", resource: "*", effect: "allow" },
      { action: "read", resource: "*.env", effect: "ask" },
      { action: "read", resource: "*.env.*", effect: "ask" },
      { action: "read", resource: "*.env.example", effect: "allow" },
    ]
    const cwd = "/Users/test/repo"
    const planDir = "/Users/test/.opencode/plan"

    // 1. Build agent: workspace edits/reads allowed, .env asks with no save, .env.example allowed.
    const buildEditPlan = buildPermissionPlan(
      { kind: "edit", locations: [{ path: "/Users/test/repo/src/a.ts" }] },
      cwd,
      { agent: "build", platform: "darwin" },
    )
    assert.equal(evaluateLikeOpenCode(defaultAgentRules, [], "edit", buildEditPlan.requests[0]!.resources, "darwin"), "allow")

    const envPlan = buildPermissionPlan(
      { kind: "read", locations: [{ path: "/Users/test/repo/.env" }] },
      cwd,
      { agent: "build", platform: "darwin" },
    )
    assert.equal(evaluateLikeOpenCode(defaultAgentRules, [], "read", envPlan.requests[0]!.resources, "darwin"), "ask")
    assert.equal(envPlan.requests[0]!.save, undefined)

    const envExPlan = buildPermissionPlan(
      { kind: "read", locations: [{ path: "/Users/test/repo/.env.example" }] },
      cwd,
      { agent: "build", platform: "darwin" },
    )
    assert.equal(evaluateLikeOpenCode(defaultAgentRules, [], "read", envExPlan.requests[0]!.resources, "darwin"), "allow")

    // 2. Plan agent: denies edit/delete/move even with saved Always-Allow, permits ~/.opencode/plan/*.
    const planRules: PermissionRule[] = [
      ...defaultAgentRules,
      { action: "edit", resource: "*", effect: "deny" },
      { action: "edit", resource: `${planDir}/*`, effect: "allow" },
    ]
    const savedEditAllow: PermissionRule[] = [{ action: "edit", resource: "*", effect: "allow" }]

    const wsEdit = buildPermissionPlan(
      { kind: "edit", locations: [{ path: "/Users/test/repo/src/a.ts" }] },
      cwd,
      { agent: "plan", platform: "darwin" },
    )
    assert.equal(evaluateLikeOpenCode(planRules, savedEditAllow, "edit", wsEdit.requests[0]!.resources, "darwin"), "deny")

    const wsDelete = buildPermissionPlan(
      { kind: "delete", locations: [{ path: "/Users/test/repo/tmp.txt" }] },
      cwd,
      { agent: "plan", platform: "darwin" },
    )
    assert.equal(evaluateLikeOpenCode(planRules, savedEditAllow, "edit", wsDelete.requests[0]!.resources, "darwin"), "deny")

    const planFileEdit = buildPermissionPlan(
      { kind: "edit", locations: [{ path: "/Users/test/.opencode/plan/my-plan.md" }] },
      cwd,
      { agent: "plan", platform: "darwin" },
    )
    assert.deepEqual(planFileEdit.requests.map((r) => r.action), ["external_directory", "edit"])
    assert.equal(
      evaluateLikeOpenCode(planRules, [], "edit", planFileEdit.requests[1]!.resources, "darwin"),
      "allow",
    )

    // 3. Explore agent: read/grep/glob/shell/webfetch/websearch allowed, edit/delete/move denied.
    const exploreRules: PermissionRule[] = [
      { action: "*", resource: "*", effect: "deny" },
      { action: "shell", resource: "*", effect: "allow" },
      { action: "grep", resource: "*", effect: "allow" },
      { action: "glob", resource: "*", effect: "allow" },
      { action: "webfetch", resource: "*", effect: "allow" },
      { action: "websearch", resource: "*", effect: "allow" },
      { action: "read", resource: "*", effect: "allow" },
      { action: "read", resource: "*.env", effect: "ask" },
      { action: "external_directory", resource: "*", effect: "allow" },
    ]
    assert.equal(evaluateLikeOpenCode(exploreRules, [], "edit", ["src/a.ts"], "darwin"), "deny")
    assert.equal(evaluateLikeOpenCode(exploreRules, [], "grep", ["TODO"], "darwin"), "allow")
    assert.equal(evaluateLikeOpenCode(exploreRules, [], "read", ["README.md"], "darwin"), "allow")

    // 4. Custom read-only agent & opencode.jsonc rules + macOS vs Linux case sensitivity.
    const customReadOnly: PermissionRule[] = [
      ...defaultAgentRules,
      { action: "edit", resource: "*", effect: "deny" },
      { action: "shell", resource: "*", effect: "ask" },
      { action: "shell", resource: "git status *", effect: "allow" },
      { action: "shell", resource: "git push *", effect: "deny" },
    ]
    assert.equal(evaluateLikeOpenCode(customReadOnly, [], "edit", ["src/a.ts"], "linux"), "deny")
    assert.equal(evaluateLikeOpenCode(customReadOnly, [], "shell", ["git status --short"], "linux"), "allow")
    assert.equal(evaluateLikeOpenCode(customReadOnly, [], "shell", ["git push origin main"], "linux"), "deny")
    assert.equal(hasActionDeny(customReadOnly, "shell", "linux"), true)

    const caseRule: PermissionRule[] = [{ action: "edit", resource: "src/Secret.ts", effect: "deny" }]
    assert.equal(evaluateLikeOpenCode(caseRule, [], "edit", ["src/secret.ts"], "darwin"), "deny")
    assert.equal(evaluateLikeOpenCode(caseRule, [], "edit", ["src/secret.ts"], "linux"), "ask")
  })

  it("maps agent names to ACP session modes", () => {
    assert.equal(desiredAcpModeForAgent("plan"), "plan")
    assert.equal(desiredAcpModeForAgent("PLAN"), "plan")
    assert.equal(desiredAcpModeForAgent("build"), "default")
    assert.equal(desiredAcpModeForAgent("explore"), "default")
    assert.equal(desiredAcpModeForAgent(undefined), "default")
  })

  it("classifies direct, Tool.Error-wrapped, and FiberFailure permission denials without hiding real bugs", () => {
    const correctedInner = Object.assign(new Error("Use vitest instead"), { _tag: "Permission.CorrectedError" })
    const wrappedCorrected = Object.assign(new Error("Use vitest instead"), {
      name: "Tool.Error",
      error: correctedInner,
    })
    assert.equal(isExpectedPermissionDenial(wrappedCorrected), true)

    const blockedInner = Object.assign(new Error("Permission denied: edit"), { _tag: "Permission.BlockedError" })
    const wrappedBlocked = Object.assign(new Error("Permission denied: edit"), { cause: blockedInner })
    assert.equal(isExpectedPermissionDenial(wrappedBlocked), true)

    const declined = Object.assign(new Error("User declined"), { _tag: "Permission.DeclinedError" })
    assert.equal(isExpectedPermissionDenial(declined), true)

    assert.equal(isExpectedPermissionDenial(new TypeError("Cannot read properties of undefined")), false)
    assert.equal(isExpectedPermissionDenial(new Error("Database socket closed")), false)
  })
})
