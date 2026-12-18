import { describe, it } from "node:test"
import assert from "node:assert/strict"
import {
  buildElicitationContent,
  formatOpenCodeQuestionResult,
  isAskQuestionUpdate,
  parseAskQuestions,
  parseElicitationSchema,
  toOpenCodeQuestionInput,
} from "../src/questions.ts"

describe("questions helpers", () => {
  it("identifies ask_question updates case-insensitively", () => {
    assert.equal(isAskQuestionUpdate({ name: "ask_question" }), true)
    assert.equal(isAskQuestionUpdate({ name: " ASK_QUESTION " }), true)
    assert.equal(isAskQuestionUpdate({ name: "read_file" }), false)
    assert.equal(isAskQuestionUpdate(undefined), false)
  })

  it("parses array and JSON-string ask_question payloads and deduplicates options", () => {
    const parsedFromObject = parseAskQuestions({
      questions: [
        {
          question: "  Which color?  ",
          header: " Color ",
          options: [" (Recommended) Blue ", { label: "Red" }, "(Recommended) Blue", "", "  "],
          is_multi_select: false,
        },
        {
          question: "Pick toppings",
          options: ["Cheese", "Basil"],
          is_multi_select: true,
        },
        {
          question: "   ",
          options: ["Ignored"],
        },
      ],
    })

    assert.deepEqual(parsedFromObject, [
      {
        question: "Which color?",
        header: "Color",
        options: ["(Recommended) Blue", "Red"],
        isMultiSelect: false,
      },
      {
        question: "Pick toppings",
        options: ["Cheese", "Basil"],
        isMultiSelect: true,
      },
    ])

    const parsedFromJsonString = parseAskQuestions({
      questions: JSON.stringify([
        { question: "Confirm?", options: ["Yes", "No"], multiple: true },
      ]),
    })
    assert.deepEqual(parsedFromJsonString, [
      {
        question: "Confirm?",
        options: ["Yes", "No"],
        isMultiSelect: true,
      },
    ])

    assert.deepEqual(parseAskQuestions({ questions: "{bad json" }), [])
    assert.deepEqual(parseAskQuestions(undefined), [])
  })

  it("maps normalized questions to OpenCode question input", () => {
    const normalized = parseAskQuestions({
      questions: [
        {
          question: "Which layers should we design?",
          options: ["(Recommended) Schema + API", "Full stack"],
          is_multi_select: false,
        },
        {
          question: "Select target packages",
          header: "Packages",
          options: ["api", "ui"],
          is_multi_select: true,
        },
        {
          question: "Any notes?",
          options: [],
          is_multi_select: true,
        },
      ],
    })

    assert.deepEqual(toOpenCodeQuestionInput(normalized), {
      questions: [
        {
          question: "Which layers should we design?",
          options: [{ label: "(Recommended) Schema + API" }, { label: "Full stack" }],
          multiple: false,
        },
        {
          question: "Select target packages",
          header: "Packages",
          options: [{ label: "api" }, { label: "ui" }],
          multiple: true,
        },
        {
          question: "Any notes?",
          options: [],
          multiple: true,
        },
      ],
    })
  })

  it("formats OpenChamber Q&A summaries safely", () => {
    const single = parseAskQuestions({
      questions: [{ question: 'What does "modularization" mean?', options: ["A", "B"] }],
    })

    const summary = formatOpenCodeQuestionResult(single, [['Use "portable" layout']])
    const outerMatch = summary.match(/^User has answered your questions:\s*(.+?)\.\s*You can now/s)
    assert.ok(outerMatch)
    const pairs = [...outerMatch[1]!.matchAll(/"([^"]+)"="([^"]*(?:[^"\\]|\\.)*)"/g)]
    assert.deepEqual(
      pairs.map((m) => [m[1], m[2]]),
      [["What does 'modularization' mean?", "Use 'portable' layout"]],
    )

    const multi = parseAskQuestions({
      questions: [
        { question: "Color?", options: ["Red", "Blue"], is_multi_select: false },
        { question: "Toppings?", options: ["Cheese", "Basil"], is_multi_select: true },
        { question: "Size?", options: ["S", "L"], is_multi_select: false },
      ],
    })
    assert.equal(
      formatOpenCodeQuestionResult(multi, [["Blue"], ["Cheese", "Basil"], []]),
      'User has answered your questions: "Color?"="Blue", "Toppings?"="Cheese, Basil", "Size?"="Unanswered". You can now continue with the user\'s answers in mind.',
    )
  })

  it("parses requestedSchema into form fields and maps 3-question answers without duplication", () => {
    const requestedSchema = {
      type: "object",
      properties: {
        q1: {
          type: "string",
          title: "Color?",
          oneOf: [
            { const: "1", title: "Red" },
            { const: "2", title: "Blue" },
          ],
        },
        q1_other: {
          type: "string",
          title: "Other",
          description: "Optional free-form answer to: Color?",
        },
        q2: {
          type: "array",
          title: "Tags?",
          items: {
            anyOf: [
              { const: "1", title: "Alpha" },
              { const: "2", title: "Beta" },
              { const: "3", title: "Gamma" },
            ],
          },
        },
        q2_other: {
          type: "string",
          title: "Other",
          description: "Optional free-form answer to: Tags?",
        },
        q3: {
          type: "string",
          title: "Priority?",
          oneOf: [
            { const: "1", title: "(Recommended) Normal" },
            { const: "2", title: "Urgent" },
          ],
        },
        q3_other: {
          type: "string",
          title: "Other",
          description: "Optional free-form answer to: Priority?",
        },
      },
    }

    const fallbackQuestions = parseAskQuestions({
      questions: [
        { question: "Color?", header: "Color", options: ["Red", "Blue"], is_multi_select: false },
        { question: "Tags?", options: ["Alpha", "Beta", "Gamma"], is_multi_select: true },
        { question: "Priority?", options: ["(Recommended) Normal", "Urgent"], is_multi_select: false },
      ],
    })

    const parsed = parseElicitationSchema(requestedSchema, fallbackQuestions)
    assert.deepEqual(parsed.fields, [
      {
        key: "q0",
        title: "Color",
        description: "Color?",
        type: "string",
        options: [
          { value: "Red", label: "Red" },
          { value: "Blue", label: "Blue" },
        ],
        custom: true,
      },
      {
        key: "q1",
        title: "Tags?",
        type: "multiselect",
        options: [
          { value: "Alpha", label: "Alpha" },
          { value: "Beta", label: "Beta" },
          { value: "Gamma", label: "Gamma" },
        ],
        custom: true,
      },
      {
        key: "q2",
        title: "Priority?",
        type: "string",
        options: [
          { value: "(Recommended) Normal", label: "(Recommended) Normal" },
          { value: "Urgent", label: "Urgent" },
        ],
        custom: true,
      },
    ])

    const combined = buildElicitationContent(parsed, {
      q0: "Blue",
      q1: ["Alpha", "Gamma", "custom write-in text"],
      q2: "(Recommended) Normal",
    })
    assert.deepEqual(combined, {
      content: {
        q1: "2",
        q2: ["1", "3"],
        q2_other: "custom write-in text",
        q3: "1",
      },
      answers: [
        ["Blue"],
        ["Alpha", "Gamma", "custom write-in text"],
        ["(Recommended) Normal"],
      ],
    })

    // Duplicated single-select title dedupes: no spurious q1_other text.
    assert.deepEqual(buildElicitationContent(parsed, { q0: ["Blue", "Blue"] }).content, { q1: "2" })
  })

  it("handles write-in-only, skipped questions, and plain scalar schemas", () => {
    const twoQ = parseElicitationSchema({
      type: "object",
      properties: {
        q1: {
          type: "string",
          title: "Fruit?",
          oneOf: [
            { const: "1", title: "Red" },
            { const: "2", title: "Blue" },
          ],
        },
        q1_other: { type: "string", title: "Other" },
        q2: {
          type: "array",
          title: "Toppings?",
          items: {
            anyOf: [
              { const: "1", title: "Nuts" },
              { const: "2", title: "Sprinkles" },
            ],
          },
        },
        q2_other: { type: "string", title: "Other" },
      },
    })

    // Write-in only for q2 populates q2_other only; the matched q1 title maps to its const.
    assert.deepEqual(
      buildElicitationContent(twoQ, {
        q0: "Blue",
        q1: ["Caramel only"],
      }),
      {
        content: {
          q1: "2",
          q2_other: "Caramel only",
        },
        answers: [["Blue"], ["Caramel only"]],
      },
    )

    // Skipping q0 while answering q1 must not let q0 steal q1's field key.
    assert.deepEqual(buildElicitationContent(twoQ, { q1: ["Nuts"] }), {
      content: { q2: ["1"] },
      answers: [[], ["Nuts"]],
    })

    // Generic non-ask_question schema types
    const generic = parseElicitationSchema({
      type: "object",
      properties: {
        confirm: { type: "boolean", title: "Confirm deploy?", description: "Production flag", default: true },
        retries: { type: "integer", title: "Retries", minimum: 0, maximum: 10, default: 2 },
        ratio: { type: "number", title: "Threshold", minimum: 0, maximum: 1, default: 0.5 },
        note: { type: "string", title: "Release note" },
        env: { type: "string", title: "Environment", enum: ["staging", "prod"] },
      },
    })
    assert.deepEqual(generic.fields, [
      { key: "q0", title: "Confirm deploy?", description: "Production flag", type: "boolean", default: true },
      { key: "q1", title: "Retries", type: "integer", minimum: 0, maximum: 10, default: 2 },
      { key: "q2", title: "Threshold", type: "number", minimum: 0, maximum: 1, default: 0.5 },
      { key: "q3", title: "Release note", type: "string" },
      {
        key: "q4",
        title: "Environment",
        type: "string",
        options: [
          { value: "staging", label: "staging" },
          { value: "prod", label: "prod" },
        ],
      },
    ])
    assert.deepEqual(
      buildElicitationContent(generic, {
        q0: true,
        q1: 3,
        q2: 0.75,
        q3: "Ship it",
        q4: "prod",
      }),
      {
        content: {
          confirm: true,
          retries: 3,
          ratio: 0.75,
          note: "Ship it",
          env: "prod",
        },
        answers: [["true"], ["3"], ["0.75"], ["Ship it"], ["prod"]],
      },
    )
    assert.deepEqual(parseElicitationSchema(undefined), { fields: [], descriptors: [], questions: [] })
  })

  it("parses native boolean/integer/number answers strictly and omits unparseable values", () => {
    const scalarSchema = parseElicitationSchema({
      type: "object",
      properties: {
        flag: { type: "boolean", title: "Enable?" },
        retries: { type: "integer", title: "Retries" },
        ratio: { type: "number", title: "Threshold" },
      },
    })

    // Falsy native scalar values (false, 0) must be preserved, not treated as missing.
    assert.deepEqual(
      buildElicitationContent(scalarSchema, { q0: false, q1: 0, q2: 0 }),
      {
        content: { flag: false, retries: 0, ratio: 0 },
        answers: [["false"], ["0"], ["0"]],
      },
    )

    for (const [rawBool, expectedBool] of [
      ["true", true],
      ["True", true],
      ["false", false],
      ["FALSE", false],
    ] as const) {
      const res = buildElicitationContent(scalarSchema, { q0: rawBool })
      assert.equal(res.content.flag, expectedBool)
    }

    for (const [rawInt, expectedInt] of [
      [42, 42],
      ["42", 42],
      ["-7", -7],
    ] as const) {
      const res = buildElicitationContent(scalarSchema, { q1: rawInt })
      assert.equal(res.content.retries, expectedInt)
    }

    assert.equal(buildElicitationContent(scalarSchema, { q2: "1.25" }).content.ratio, 1.25)

    // Unparseable boolean, integer, and number inputs are omitted rather than echoed raw.
    for (const badInt of ["3.7", "10abc", "1e3", "", 3.7]) {
      const res = buildElicitationContent(scalarSchema, { q1: badInt })
      assert.equal("retries" in res.content, false)
      assert.deepEqual(res.answers[1], [])
    }
    for (const badNum of ["abc", "", "0x10", Number.NaN]) {
      const res = buildElicitationContent(scalarSchema, { q2: badNum })
      assert.equal("ratio" in res.content, false)
      assert.deepEqual(res.answers[2], [])
    }
    // yes/no/1/0 are not canonical boolean literals: omitted, not coerced.
    for (const badBool of ["maybe", "", "YES", "No", "1", "0"]) {
      const res = buildElicitationContent(scalarSchema, { q0: badBool })
      assert.equal("flag" in res.content, false)
      assert.deepEqual(res.answers[0], [])
    }
  })

  it("keeps non-select *_other properties as their own fields and passes freeform array answers unsplit", () => {
    const schema = parseElicitationSchema({
      type: "object",
      properties: {
        name: { type: "string", title: "Service name" },
        name_other: { type: "string", title: "Alias" },
        tags: { type: "array", title: "Tags", items: { type: "string" } },
        tags_other: { type: "string", title: "Extra tag" },
        ports: { type: "array", title: "Ports", items: { type: "integer" } },
      },
    })

    assert.deepEqual(
      schema.fields.map((f) => ({ key: f.key, title: f.title, type: f.type })),
      [
        { key: "q0", title: "Service name", type: "string" },
        { key: "q1", title: "Alias", type: "string" },
        { key: "q2", title: "Tags", type: "string" },
        { key: "q3", title: "Extra tag", type: "string" },
        { key: "q4", title: "Ports", type: "string" },
      ],
    )

    // A single string containing commas/newlines is ONE freeform item: answers
    // are never delimiter-split into several items sent to the producer.
    assert.deepEqual(
      buildElicitationContent(schema, {
        q0: "api",
        q1: "gateway",
        q2: "alpha, beta\ngamma",
        q3: "extra tag",
        q4: ["80", "443"],
      }),
      {
        content: {
          name: "api",
          name_other: "gateway",
          tags: ["alpha, beta\ngamma"],
          tags_other: "extra tag",
          ports: [80, 443],
        },
        answers: [["api"], ["gateway"], ["alpha, beta\ngamma"], ["extra tag"], ["80", "443"]],
      },
    )

    // Programmatic array answers also work directly.
    assert.deepEqual(buildElicitationContent(schema, { q2: ["alpha", "beta"] }).content, {
      tags: ["alpha", "beta"],
    })

    // Typed (integer) freeform arrays are presented as one string field, so a
    // comma-joined answer splits unambiguously: typed items contain no commas.
    assert.deepEqual(buildElicitationContent(schema, { q4: "80, 443" }).content, {
      ports: [80, 443],
    })
  })

  it("honors required[], passes plain scalars through, and falls back to question text in schema order", () => {
    const typedSchema = parseElicitationSchema({
      type: "object",
      required: ["level", "note"],
      properties: {
        level: { type: "string", title: "Level", enum: ["low", "high"] },
        note: { type: "string", title: "Note" },
        retries: { type: "integer", title: "Retries" },
      },
    })

    assert.equal(typedSchema.fields[0]?.required, true)
    assert.equal(typedSchema.fields[1]?.required, true)
    assert.equal("required" in (typedSchema.fields[2] ?? {}), false)

    // String enum option matches by title; plain integer scalar coerces from
    // its string form; an unparseable integer is omitted rather than echoed.
    assert.deepEqual(
      buildElicitationContent(typedSchema, {
        q0: "low",
        q1: "hello",
        q2: "5",
      }),
      {
        content: {
          level: "low",
          note: "hello",
          retries: 5,
        },
        answers: [["low"], ["hello"], ["5"]],
      },
    )
    assert.deepEqual(buildElicitationContent(typedSchema, { q2: "not-a-number" }), {
      content: {},
      answers: [[], [], []],
    })

    // Reordered schema properties (q2 before q1) with omitted titles inherit fallbackQuestions accurately in descriptor order.
    const fallbackQuestions = parseAskQuestions({
      questions: [
        { question: "First question?", header: "First", options: ["A"], is_multi_select: false },
        { question: "Second question?", header: "Second", options: ["B"], is_multi_select: false },
      ],
    })
    const reordered = parseElicitationSchema(
      {
        type: "object",
        properties: {
          q2: { type: "string", enum: ["B"] },
          q1: { type: "string", enum: ["A"] },
        },
      },
      fallbackQuestions,
    )
    assert.deepEqual(
      reordered.questions.map((q) => ({ question: q.question, header: q.header })),
      [
        { question: "Second question?", header: "Second" },
        { question: "First question?", header: "First" },
      ],
    )
  })

  it("passes extra single_select values through as joined text when no *_other companion exists", () => {
    const schema = parseElicitationSchema({
      type: "object",
      properties: {
        tier: {
          type: "string",
          title: "Tier?",
          oneOf: [
            { const: "1", title: "Free" },
            { const: "2", title: "Pro" },
          ],
        },
      },
    })

    // Extra values are not silently dropped: with no *_other companion to
    // carry them, the joined text passes through plainly as the answer.
    assert.deepEqual(
      buildElicitationContent(schema, { q0: ["Pro", "extra note ignored"] }),
      {
        content: { tier: "Pro, extra note ignored" },
        answers: [["Pro, extra note ignored"]],
      },
    )

    // Duplicated titles dedupe to the single const mapping, not joined text.
    assert.deepEqual(buildElicitationContent(schema, { q0: ["Pro", "Pro"] }), {
      content: { tier: "2" },
      answers: [["Pro"]],
    })
  })

  it("reads answers strictly by form field key so omitted questions never collide", () => {
    const overlapping = parseElicitationSchema({
      type: "object",
      properties: {
        q1: {
          type: "string",
          title: "Color?",
          oneOf: [
            { const: "1", title: "Red" },
            { const: "2", title: "Blue" },
          ],
        },
        q2: {
          type: "array",
          title: "Toppings?",
          items: { anyOf: [{ const: "1", title: "Nuts" }] },
        },
      },
    })

    assert.deepEqual(buildElicitationContent(overlapping, { q1: ["Nuts"] }), {
      content: { q2: ["1"] },
      answers: [[], ["Nuts"]],
    })
  })

  it("routes numeric custom write-ins to *_other without colliding with option consts", () => {
    const schema = parseElicitationSchema({
      type: "object",
      properties: {
        q1: {
          type: "string",
          title: "Color?",
          oneOf: [
            { const: "1", title: "Red" },
            { const: "2", title: "Blue" },
          ],
        },
        q1_other: { type: "string", title: "Other" },
        q2: {
          type: "array",
          title: "Toppings?",
          items: {
            anyOf: [
              { const: "1", title: "Nuts" },
              { const: "2", title: "Sprinkles" },
            ],
          },
        },
        q2_other: { type: "string", title: "Other" },
      },
    })

    assert.deepEqual(buildElicitationContent(schema, { q0: "1", q1: ["2"] }), {
      content: {
        q1_other: "1",
        q2_other: "2",
      },
      answers: [["1"], ["2"]],
    })
  })

  it("falls through to scalar passthrough for non-string typed or non-string const oneOf/anyOf schemas", () => {
    const schema = parseElicitationSchema({
      type: "object",
      properties: {
        level: {
          type: "integer",
          title: "Level",
          oneOf: [
            { const: 1, title: "One" },
            { const: 2, title: "Two" },
          ],
        },
        flag: {
          oneOf: [{ const: 1, title: "One" }],
        },
      },
    })

    assert.deepEqual(schema.fields, [
      { key: "q0", title: "Level", type: "integer" },
      { key: "q1", title: "flag", type: "string" },
    ])
    assert.deepEqual(buildElicitationContent(schema, { q0: "2", q1: "custom" }), {
      content: { level: 2, flag: "custom" },
      answers: [["2"], ["custom"]],
    })

    // Mixed-type lists poison the whole option list (no per-entry filtering):
    // one numeric const in oneOf, or one numeric entry in enum, yields plain
    // scalar fields instead of a partial select.
    const mixed = parseElicitationSchema({
      type: "object",
      properties: {
        pick: {
          type: "string",
          title: "Pick",
          oneOf: [
            { const: 1, title: "One" },
            { const: "2", title: "Two" },
          ],
        },
        env: { type: "string", title: "Env", enum: ["staging", 2, "prod"] },
        contact: {
          anyOf: [
            { type: "string", title: "Email" },
            { type: "null", title: "None" },
          ],
        },
        mode: {
          oneOf: [
            { const: "preset", title: "Preset" },
            { type: "integer", title: "Custom" },
          ],
        },
        badEntry: {
          oneOf: [null, { const: "1", title: "Red" }],
        },
      },
    })
    assert.deepEqual(mixed.fields, [
      { key: "q0", title: "Pick", type: "string" },
      { key: "q1", title: "Env", type: "string" },
      { key: "q2", title: "contact", type: "string" },
      { key: "q3", title: "mode", type: "string" },
      { key: "q4", title: "badEntry", type: "string" },
    ])
    assert.deepEqual(
      buildElicitationContent(mixed, {
        q0: "Two",
        q1: "prod",
        q2: "a@b.com",
        q3: "Preset",
        q4: "Red",
      }),
      {
        content: {
          pick: "Two",
          env: "prod",
          contact: "a@b.com",
          mode: "Preset",
          badEntry: "Red",
        },
        answers: [["Two"], ["prod"], ["a@b.com"], ["Preset"], ["Red"]],
      },
    )
  })

  it("forwards string and multiselect defaults, mapping const defaults to option titles", () => {
    const schema = parseElicitationSchema({
      type: "object",
      properties: {
        note: { type: "string", title: "Note", default: "hello" },
        color: {
          type: "string",
          title: "Color?",
          default: "2",
          oneOf: [
            { const: "1", title: "Red" },
            { const: "2", title: "Blue" },
          ],
        },
        tags: {
          type: "array",
          title: "Tags?",
          default: ["1", "custom-val"],
          items: {
            anyOf: [
              { const: "1", title: "Alpha" },
              { const: "2", title: "Beta" },
            ],
          },
        },
        level: {
          type: "string",
          title: "Level?",
          default: "high",
          enum: ["low", "high"],
        },
        count: { type: "integer", title: "Count", default: 1.5 },
        ratio: { type: "number", title: "Ratio", default: 1.5 },
      },
    })

    assert.deepEqual(schema.fields, [
      { key: "q0", title: "Note", type: "string", default: "hello" },
      {
        key: "q1",
        title: "Color?",
        type: "string",
        options: [
          { value: "Red", label: "Red" },
          { value: "Blue", label: "Blue" },
        ],
        default: "Blue",
      },
      {
        key: "q2",
        title: "Tags?",
        type: "multiselect",
        options: [
          { value: "Alpha", label: "Alpha" },
          { value: "Beta", label: "Beta" },
        ],
        default: ["Alpha", "custom-val"],
      },
      {
        key: "q3",
        title: "Level?",
        type: "string",
        options: [
          { value: "low", label: "low" },
          { value: "high", label: "high" },
        ],
        default: "high",
      },
      // Fractional integer defaults are dropped (parseScalarAnswer rejects
      // them too); fractional number defaults are forwarded.
      { key: "q4", title: "Count", type: "integer" },
      { key: "q5", title: "Ratio", type: "number", default: 1.5 },
    ])
  })

  it("emits custom: true only on selects with a companion *_other property", () => {
    const schema = parseElicitationSchema({
      type: "object",
      properties: {
        closedSingle: {
          type: "string",
          title: "Closed Single",
          oneOf: [
            { const: "1", title: "One" },
            { const: "2", title: "Two" },
          ],
        },
        closedEnum: { type: "string", title: "Closed Enum", enum: ["a", "b"] },
        closedMulti: {
          type: "array",
          title: "Closed Multi",
          items: {
            anyOf: [
              { const: "1", title: "Alpha" },
              { const: "2", title: "Beta" },
            ],
          },
        },
        plainText: { type: "string", title: "Plain Text" },
        freeformTags: { type: "array", title: "Freeform Tags", items: { type: "string" } },
        openSingle: {
          type: "string",
          title: "Open Single",
          oneOf: [{ const: "1", title: "Yes" }],
        },
        openSingle_other: { type: "string", title: "Other" },
        openMulti: {
          type: "array",
          title: "Open Multi",
          items: { anyOf: [{ const: "1", title: "X" }] },
        },
        openMulti_other: { type: "string", title: "Other" },
      },
    })

    for (let i = 0; i < 5; i++) {
      assert.equal("custom" in schema.fields[i]!, false, `field q${i} should omit custom`)
    }
    assert.equal((schema.fields[5] as any).custom, true)
    assert.equal((schema.fields[6] as any).custom, true)
  })
})
