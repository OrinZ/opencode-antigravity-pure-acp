import { describe, it } from "node:test"
import assert from "node:assert/strict"
import {
  DEFAULT_MAX_HISTORY_CHARS,
  MAX_HISTORY_CHARS,
  MIN_HISTORY_CHARS,
  extractInterveningMessages,
  findLatestUserTurnIndices,
  formatPriorHistory,
  historyCharBudgetForContextLimit,
  latestUserTurnId,
} from "../src/history.ts"

describe("formatPriorHistory", () => {
  it("returns undefined for empty, system-only, reasoning-only, or placeholder-only input", () => {
    assert.equal(formatPriorHistory([]), undefined)
    assert.equal(
      formatPriorHistory([
        null,
        { role: "system", content: [{ type: "text", text: "System prompt" }] },
        { role: "assistant", content: [{ type: "reasoning", text: "Private chain of thought" }] },
        { role: "assistant", content: [{ type: "text", text: "[Prior assistant step]" }] },
        { role: "user", content: [] },
      ]),
      undefined,
    )
  })

  it("formats user and assistant prose and attachment labels without base64 or system/reasoning leaks", () => {
    const hugeBase64 = "A".repeat(500)
    const formatted = formatPriorHistory([
      { role: "system", content: "Never leak outer system prompts" },
      {
        role: "user",
        content: [
          { type: "text", text: "Inspect config" },
          { type: "text", text: "Attached file: C:/repo/spec.pdf" },
          { type: "file", mediaType: "application/pdf", filename: "spec.pdf", data: hugeBase64 },
          { type: "file", mediaType: "image/png", filename: "shot.png", data: hugeBase64 },
        ],
      },
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "Thinking carefully..." },
          { type: "text", text: "Let me read the files." },
        ],
      },
    ])

    assert.ok(formatted)
    assert.equal(formatted.includes("Never leak outer system prompts"), false)
    assert.equal(formatted.includes("Thinking carefully"), false)
    assert.equal(formatted.includes(hugeBase64), false)
    assert.ok(formatted.startsWith("<prior_conversation>\n"))
    assert.ok(formatted.endsWith("\n</prior_conversation>"))
    assert.ok(formatted.includes("[User]\nInspect config\nAttached file: C:/repo/spec.pdf\n[Attached file: shot.png]"))
    assert.equal((formatted.match(/spec\.pdf/g) ?? []).length, 1)
    assert.ok(formatted.includes("[Assistant]\nLet me read the files."))
  })

  it("formats inline and separate tool calls and results including errors", () => {
    const formatted = formatPriorHistory([
      {
        role: "assistant",
        content: [
          { type: "text", text: "Let me read the files." },
          { type: "tool-call", toolName: "read_file", input: { path: "src/index.ts" } },
          { type: "tool-result", toolName: "read_file", output: { type: "text", value: "export default {}" } },
          {
            type: "tool-call",
            toolName: "run_cmd",
            args: { command: "git status" },
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolName: "run_cmd",
            output: { type: "error-text", value: "Permission denied\non line 2" },
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            name: "legacy_tool",
            resultType: "error",
            result: { error: { message: "bad input" }, content: [{ type: "text", text: "details" }] },
          },
          {
            type: "tool-result",
            toolName: "json_tool",
            output: { type: "json", value: { ok: true } },
          },
          {
            type: "tool-result",
            toolName: "content_tool",
            output: { type: "content", value: [{ type: "text", text: "chunk" }, { type: "media" }] },
          },
        ],
      },
    ])

    assert.ok(formatted)
    assert.ok(
      formatted.includes(
        [
          "[Assistant]",
          "Let me read the files.",
          '[Tool call: read_file({"path":"src/index.ts"})]',
          "[Tool result (read_file): export default {}]",
          '[Tool call: run_cmd({"command":"git status"})]',
          "[Tool result (run_cmd): error: Permission denied on line 2]",
          "[Tool result (legacy_tool): error: bad input details]",
          '[Tool result (json_tool): {"ok":true}]',
          "[Tool result (content_tool): chunk [media]]",
        ].join("\n"),
      ),
    )
  })

  it("enforces maxChars by keeping the initial turn and recent tail with an omission marker", () => {
    const multi = formatPriorHistory(
      [
        { role: "user", content: [{ type: "text", text: "Initial goal: " + "g".repeat(200) }] },
        { role: "assistant", content: [{ type: "text", text: "Middle 1: " + "a".repeat(200) }] },
        { role: "user", content: [{ type: "text", text: "Middle 2: " + "b".repeat(200) }] },
        { role: "assistant", content: [{ type: "text", text: "Most recent answer right before btw" }] },
      ],
      { maxChars: 240 },
    )
    assert.ok(multi)
    assert.ok(multi.includes("Initial goal:"))
    assert.ok(multi.includes("earlier message(s) omitted due to history size limit"))
    assert.ok(multi.includes("Most recent answer right before btw"))
    assert.equal(multi.includes("Middle 1:"), false)
    assert.equal(multi.includes("Middle 2:"), false)

    const bodyStart = multi.indexOf("[User]")
    const bodyEnd = multi.lastIndexOf("\n</prior_conversation>")
    const innerBody = multi.slice(bodyStart, bodyEnd)
    assert.ok(innerBody.length <= 240, `expected body <= 240 chars, got ${innerBody.length}`)

    for (const smallMax of [100, 40, 10]) {
      const bounded = formatPriorHistory(
        [
          { role: "user", content: [{ type: "text", text: "Initial goal: " + "g".repeat(200) }] },
          { role: "assistant", content: [{ type: "text", text: "Middle 1: " + "a".repeat(200) }] },
          { role: "assistant", content: [{ type: "text", text: "Recent conclusion: " + "z".repeat(200) }] },
        ],
        { maxChars: smallMax },
      )
      assert.ok(bounded)
      const bStart = bounded.indexOf("[User]")
      const bEnd = bounded.lastIndexOf("\n</prior_conversation>")
      const bInner = bounded.slice(bStart, bEnd)
      assert.ok(bInner.length <= smallMax, `expected body <= ${smallMax} chars, got ${bInner.length}`)
    }
  })

  it("truncates an oversized single entry within maxChars", () => {
    const single = formatPriorHistory(
      [{ role: "user", content: [{ type: "text", text: "X".repeat(500) }] }],
      { maxChars: 120 },
    )
    assert.ok(single)
    const sStart = single.indexOf("[User]")
    const sEnd = single.lastIndexOf("\n</prior_conversation>")
    assert.ok(single.slice(sStart, sEnd).length <= 120)
    assert.ok(single.includes("...[truncated]"))
  })

  it("supports intervening conversation mode and @opencode/ai media parts without leaking base64", () => {
    const intervening = formatPriorHistory(
      [
        {
          role: "user",
          content: [
            { type: "text", text: "Turn on Claude" },
            { type: "text", text: "Attached file: C:/repo/spec.pdf" },
            {
              type: "media",
              filename: "spec.pdf",
              mediaType: "application/pdf",
              media: { source: { type: "base64", data: "AAAA" }, mediaType: "application/pdf" },
            },
            {
              type: "media",
              media: { source: { type: "base64", data: "BBBB" }, mediaType: "image/png" },
            },
          ],
        },
        { role: "assistant", content: [{ type: "text", text: "Claude reply." }] },
      ],
      { mode: "intervening" },
    )
    assert.ok(intervening)
    assert.ok(intervening.startsWith("<intervening_conversation>\n"))
    assert.ok(intervening.endsWith("\n</intervening_conversation>"))
    assert.equal(intervening.includes("<prior_conversation>"), false)
    assert.equal((intervening.match(/spec\.pdf/g) ?? []).length, 1)
    assert.ok(intervening.includes("[Attached file: image/png]"))
    assert.equal(intervening.includes("BBBB"), false)
    assert.ok(intervening.includes("[Assistant]\nClaude reply."))
  })

  it("scales history char budget behaviorally from model contextLimit", () => {
    assert.equal(historyCharBudgetForContextLimit(undefined), DEFAULT_MAX_HISTORY_CHARS)
    assert.equal(historyCharBudgetForContextLimit(0), DEFAULT_MAX_HISTORY_CHARS)
    assert.equal(historyCharBudgetForContextLimit(Number.NaN), DEFAULT_MAX_HISTORY_CHARS)

    const small = historyCharBudgetForContextLimit(60_000)
    const medium = historyCharBudgetForContextLimit(200_000)
    const large = historyCharBudgetForContextLimit(1_048_576)

    assert.equal(historyCharBudgetForContextLimit(10_000), MIN_HISTORY_CHARS)
    assert.equal(large, MAX_HISTORY_CHARS)
    assert.ok(medium > MIN_HISTORY_CHARS && medium < MAX_HISTORY_CHARS && medium < 200_000)
    assert.ok(small < medium && medium < large)
  })
})

describe("history selection helpers", () => {
  const msg = (id: string, role: string, text: string) => ({
    id,
    role,
    content: [{ type: "text", text }],
  })

  it("finds consecutive trailing user turn indices across system notices and extracts latestUserTurnId", () => {
    assert.deepEqual(findLatestUserTurnIndices([]), [])
    assert.equal(latestUserTurnId([]), undefined)
    assert.equal(latestUserTurnId(undefined), undefined)

    const messages = [
      msg("u0", "user", "Pre-assistant"),
      msg("a0", "assistant", "Done"),
      msg("s0", "system", "Ignored before turn"),
      msg("u1_c1", "user", "Comment 1"),
      msg("s1", "system", "Interleaved notice"),
      msg("u1_main", "user", "Main question"),
    ]
    assert.deepEqual(findLatestUserTurnIndices(messages), [3, 5])
    assert.equal(latestUserTurnId(messages), "u1_main")

    const noIds = [{ role: "user", content: "hi" }, { role: "user", content: "there" }]
    assert.deepEqual(findLatestUserTurnIndices(noIds), [0, 1])
    assert.equal(latestUserTurnId(noIds), undefined)

    // System notices alone do not delimit turns even when the prior turn left no assistant record.
    const noAssistantBetweenUsers = [
      msg("u1", "user", "Cancelled turn"),
      msg("s1", "system", "Date notice"),
      msg("u2", "user", "Next turn"),
    ]
    assert.deepEqual(findLatestUserTurnIndices(noAssistantBetweenUsers), [0, 2])
    assert.equal(latestUserTurnId(noAssistantBetweenUsers), "u2")
    assert.deepEqual(extractInterveningMessages(noAssistantBetweenUsers, "u1"), [])
  })

  it("extracts intervening messages for provider round-trips without replaying ACP turns or system notices", () => {
    // Normal single-assistant turn -> no intervening messages.
    assert.deepEqual(
      extractInterveningMessages([msg("u1", "user", "hi"), msg("a1", "assistant", "hey"), msg("u2", "user", "next")], "u1"),
      [],
    )

    // Multi-step ACP turn (assistant -> tool -> assistant -> system notice) -> no intervening messages.
    const acpToolMsg = {
      id: "tool1",
      role: "tool",
      content: [{ type: "tool-result", toolName: "read", output: { type: "text", value: "data" } }],
    }
    assert.deepEqual(
      extractInterveningMessages(
        [
          msg("u1", "user", "hi"),
          msg("a1", "assistant", "Calling tool"),
          acpToolMsg,
          msg("a1b", "assistant", "Done reading"),
          msg("s1", "system", "date"),
          msg("u2", "user", "next"),
        ],
        "u1",
      ),
      [],
    )

    // Interleaved system notices alone produce no intervening turns.
    assert.deepEqual(
      extractInterveningMessages(
        [
          msg("u1", "user", "hi"),
          msg("s1", "system", "notice"),
          msg("a1", "assistant", "hey"),
          msg("s2", "system", "date"),
          msg("u2", "user", "next"),
        ],
        "u1",
      ),
      [],
    )

    // Provider round-trip (Antigravity -> Claude with tool turn -> back to Antigravity).
    const toolMsg = {
      id: "tool2",
      role: "tool",
      content: [{ type: "tool-result", toolName: "read", output: { type: "text", value: "ok" } }],
    }
    assert.deepEqual(
      extractInterveningMessages(
        [
          msg("u1", "user", "First ACP"),
          msg("a1", "assistant", "ACP reply"),
          msg("u2", "user", "Switch to Claude"),
          msg("a2", "assistant", "Claude call"),
          toolMsg,
          msg("a2b", "assistant", "Claude done"),
          msg("u3", "user", "Back to ACP"),
        ],
        "u1",
      ),
      [msg("u2", "user", "Switch to Claude"), msg("a2", "assistant", "Claude call"), toolMsg, msg("a2b", "assistant", "Claude done")],
    )

    // Multi-comment round-trip (anchor on last ID of trailing ACP user turn).
    assert.deepEqual(
      extractInterveningMessages(
        [
          msg("u1_c1", "user", "Comment 1"),
          msg("u1_main", "user", "Main ACP"),
          msg("a1", "assistant", "ACP reply"),
          msg("u2", "user", "Other model Q"),
          msg("a2", "assistant", "Other model A"),
          msg("u3_c1", "user", "Comment 2"),
          msg("u3_main", "user", "Main back"),
        ],
        "u1_main",
      ),
      [msg("u2", "user", "Other model Q"), msg("a2", "assistant", "Other model A")],
    )

    // Aborted ACP turn with no assistant reply before Claude ran.
    assert.deepEqual(
      extractInterveningMessages(
        [
          msg("u1", "user", "Aborted ACP"),
          msg("u2", "user", "Other Q"),
          msg("a2", "assistant", "Other A"),
          msg("u3", "user", "Back"),
        ],
        "u1",
      ),
      [msg("u2", "user", "Other Q"), msg("a2", "assistant", "Other A")],
    )

    // Kept failed user message with no assistant reply stops before the consecutive trailing user turn.
    assert.deepEqual(
      extractInterveningMessages(
        [
          msg("u1", "user", "First ACP"),
          msg("a1", "assistant", "ACP reply"),
          msg("u2", "user", "Claude Q"),
          msg("a2", "assistant", "Claude A"),
          msg("u3_fail", "user", "Failing return"),
          msg("u3_ok", "user", "Retried return"),
        ],
        "u1",
      ),
      [msg("u2", "user", "Claude Q"), msg("a2", "assistant", "Claude A")],
    )

    // Kept failed user message followed by an empty assistant error record stays in intervening turns.
    const emptyErrAssistant = { id: "a3_err", role: "assistant", content: [] }
    assert.deepEqual(
      extractInterveningMessages(
        [
          msg("u1", "user", "First ACP"),
          msg("a1", "assistant", "ACP reply"),
          msg("u2", "user", "Claude Q"),
          msg("a2", "assistant", "Claude A"),
          msg("u3_fail", "user", "Failing return"),
          emptyErrAssistant,
          msg("u3_ok", "user", "Retried return"),
        ],
        "u1",
      ),
      [msg("u2", "user", "Claude Q"), msg("a2", "assistant", "Claude A"), msg("u3_fail", "user", "Failing return"), emptyErrAssistant],
    )

    // Missing anchor ID (e.g. after revert) -> [] without throwing or guessing.
    assert.deepEqual(
      extractInterveningMessages([msg("u1", "user", "hi"), msg("a1", "assistant", "ok"), msg("u2", "user", "next")], "missing"),
      [],
    )
  })
})
