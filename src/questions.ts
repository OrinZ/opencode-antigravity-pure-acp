export type NormalizedAskQuestion = {
  question: string
  header?: string
  options: string[]
  isMultiSelect: boolean
}

export type OpenCodeFormFieldOption = {
  value: string
  label: string
}

// Option consts are strings: the only observed producer (agy acp) emits string
// consts, and hosts answer these fields with the option title strings. Typed
// numeric/boolean schemas fall through to plain scalar passthrough instead of
// option matching.
export type ElicitationConstValue = string

type ElicitationScalarValue = string | number | boolean

export type OpenCodeFormField =
  | {
      key: string
      title: string
      description?: string
      required?: boolean
      type: "string"
      options?: OpenCodeFormFieldOption[]
      custom?: boolean
      default?: string
    }
  | {
      key: string
      title: string
      description?: string
      required?: boolean
      type: "multiselect"
      options: OpenCodeFormFieldOption[]
      custom?: boolean
      default?: string[]
    }
  | {
      key: string
      title: string
      description?: string
      required?: boolean
      type: "boolean"
      default?: boolean
    }
  | {
      key: string
      title: string
      description?: string
      required?: boolean
      type: "number" | "integer"
      minimum?: number
      maximum?: number
      default?: number
    }

export type OpenCodeQuestionToolInput = {
  questions: Array<{
    question: string
    header?: string
    options: Array<{ label: string }>
    multiple: boolean
  }>
}

export type ElicitationOptionMapping = {
  constValue: ElicitationConstValue
  title: string
}

export type ElicitationValueType = "string" | "boolean" | "number" | "integer"

export type ElicitationFieldKind =
  | "single_select"
  | "multi_select"
  | "freeform_array"
  | "string"
  | "boolean"
  | "number"
  | "integer"

export type ElicitationFieldDescriptor = {
  field: OpenCodeFormField
  propKey: string
  otherPropKey?: string
  kind: ElicitationFieldKind
  valueType?: ElicitationValueType
  options: ElicitationOptionMapping[]
}

export type ParsedElicitationForm = {
  fields: OpenCodeFormField[]
  descriptors: ElicitationFieldDescriptor[]
  questions: NormalizedAskQuestion[]
}

/**
 * Determine whether an ACP tool_call/tool_call_update notification refers to
 * Antigravity's interactive `ask_question` tool.
 */
export function isAskQuestionUpdate(update: any): boolean {
  return String(update?.name ?? "").trim().toLowerCase() === "ask_question"
}

/**
 * Parse and normalize `ask_question` arguments from ACP tool payloads into
 * clean, deduplicated question entries.
 */
export function parseAskQuestions(rawInput: any): NormalizedAskQuestion[] {
  let rawQuestions = rawInput?.questions ?? (Array.isArray(rawInput) ? rawInput : undefined)
  if (typeof rawQuestions === "string") {
    try {
      rawQuestions = JSON.parse(rawQuestions)
    } catch {
      return []
    }
  }
  if (!Array.isArray(rawQuestions)) return []

  const normalized: NormalizedAskQuestion[] = []
  for (const item of rawQuestions) {
    if (!item || typeof item !== "object") continue
    const question = typeof item.question === "string" ? item.question.trim() : ""
    if (!question) continue

    const rawHeader = typeof item.header === "string" ? item.header.trim() : ""
    const header = rawHeader || undefined

    const rawOptions = Array.isArray(item.options) ? item.options : []
    const seenOptions = new Set<string>()
    const options: string[] = []
    for (const opt of rawOptions) {
      const label =
        typeof opt === "string"
          ? opt.trim()
          : typeof opt?.label === "string"
            ? opt.label.trim()
            : ""
      if (!label || seenOptions.has(label)) continue
      seenOptions.add(label)
      options.push(label)
    }

    const isMultiSelect = item.is_multi_select === true || item.multiple === true
    normalized.push({
      question,
      ...(header ? { header } : {}),
      options,
      isMultiSelect,
    })
  }
  return normalized
}

/**
 * Format normalized questions into the OpenCode `question` tool input shape
 * expected by OpenChamber's tool-call renderer.
 */
export function toOpenCodeQuestionInput(
  questions: readonly NormalizedAskQuestion[],
): OpenCodeQuestionToolInput {
  return {
    questions: questions.map((q) => ({
      question: q.question,
      ...(q.header ? { header: q.header } : {}),
      options: q.options.map((label) => ({ label })),
      multiple: q.isMultiSelect,
    })),
  }
}

function normalizeAnswerValues(val: unknown): string[] {
  if (val === undefined || val === null) return []
  if (Array.isArray(val)) {
    return val.map((v) => String(v ?? "").trim()).filter((s) => s.length > 0)
  }
  const text = String(val).trim()
  return text.length > 0 ? [text] : []
}

function parseOptionConst(val: unknown): ElicitationConstValue | undefined {
  if (typeof val !== "string") return undefined
  const trimmed = val.trim()
  return trimmed ? trimmed : undefined
}

function asScalarType(value: unknown): ElicitationValueType | undefined {
  if (value === "string" || value === "boolean" || value === "number" || value === "integer") {
    return value
  }
  return undefined
}

function extractSchemaOptions(raw: any): ElicitationOptionMapping[] {
  if (!raw || typeof raw !== "object") return []
  if (raw.type !== undefined && raw.type !== "string") return []
  const seen = new Set<string>()
  const out: ElicitationOptionMapping[] = []

  const taggedList =
    Array.isArray(raw.oneOf) && raw.oneOf.length > 0
      ? raw.oneOf
      : Array.isArray(raw.anyOf) && raw.anyOf.length > 0
        ? raw.anyOf
        : undefined
  if (taggedList) {
    for (const entry of taggedList) {
      if (!entry || typeof entry !== "object") return []
      const constValue = parseOptionConst(entry.const)
      // Every oneOf/anyOf entry must carry a string const: non-object entries,
      // non-const union branches (e.g. { type: "null" }), or non-string consts
      // poison the option list so the field falls through to scalar passthrough.
      if (constValue === undefined) return []
      const rawTitle = typeof entry.title === "string" ? entry.title.trim() : ""
      const title = rawTitle || constValue
      if (seen.has(title)) continue
      seen.add(title)
      out.push({ constValue, title })
    }
    return out
  }

  if (Array.isArray(raw.enum) && raw.enum.length > 0) {
    const enumNames = Array.isArray(raw.enumNames) ? raw.enumNames : undefined
    for (let i = 0; i < raw.enum.length; i++) {
      const constValue = parseOptionConst(raw.enum[i])
      // As above: any non-string enum entry poisons the whole option list.
      if (constValue === undefined) return []
      const rawName = typeof enumNames?.[i] === "string" ? enumNames[i].trim() : ""
      const title = rawName || String(constValue)
      if (!title || seen.has(title)) continue
      seen.add(title)
      out.push({ constValue, title })
    }
  }
  return out
}

function hasCompanionOtherProperty(propKey: string, propMap: ReadonlyMap<string, any>): string | undefined {
  const baseSchema = propMap.get(propKey)
  if (!baseSchema || typeof baseSchema !== "object") return undefined
  const optionTarget = baseSchema.type === "array" ? baseSchema.items : baseSchema
  if (extractSchemaOptions(optionTarget).length === 0) {
    return undefined
  }
  const candidateKey = `${propKey}_other`
  const schema = propMap.get(candidateKey)
  if (!schema || typeof schema !== "object") return undefined
  if (schema.type && schema.type !== "string") return undefined
  if (extractSchemaOptions(schema).length > 0 || extractSchemaOptions(schema.items).length > 0) {
    return undefined
  }
  return candidateKey
}

function matchElicitationOption(
  val: string,
  options: readonly ElicitationOptionMapping[],
): ElicitationOptionMapping | undefined {
  return options.find((opt) => opt.title === val)
}

function asFiniteNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined
}

function parseScalarAnswer(
  rawVal: unknown,
  kind: "string" | "boolean" | "number" | "integer",
): { value: ElicitationScalarValue; display: string } | undefined {
  if (kind === "boolean") {
    if (typeof rawVal === "boolean") {
      return { value: rawVal, display: String(rawVal) }
    }
    const text = normalizeAnswerValues(rawVal).join(", ").trim()
    if (!text) return undefined
    // Only the canonical literals coerce; yes/no/1/0 are invented semantics
    // no observed producer emits, so they fall through as unparseable.
    const lower = text.toLowerCase()
    if (lower === "true") return { value: true, display: "true" }
    if (lower === "false") return { value: false, display: "false" }
    return undefined
  }

  if (kind === "integer") {
    if (typeof rawVal === "number") {
      return Number.isSafeInteger(rawVal) ? { value: rawVal, display: String(rawVal) } : undefined
    }
    const text = normalizeAnswerValues(rawVal).join(", ").trim()
    if (/^[+-]?\d+$/.test(text)) {
      const parsed = Number(text)
      if (Number.isSafeInteger(parsed)) return { value: parsed, display: String(parsed) }
    }
    return undefined
  }

  if (kind === "number") {
    if (typeof rawVal === "number") {
      return Number.isFinite(rawVal) ? { value: rawVal, display: String(rawVal) } : undefined
    }
    const text = normalizeAnswerValues(rawVal).join(", ").trim()
    // Decimal/scientific JSON-style syntax only: Number() alone would also
    // accept hex ("0x10") and other forms no producer emits.
    if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(text)) return undefined
    const parsed = Number(text)
    return Number.isFinite(parsed) ? { value: parsed, display: String(parsed) } : undefined
  }

  const joined = normalizeAnswerValues(rawVal).join(", ")
  return joined ? { value: joined, display: joined } : undefined
}

/**
 * Parse an ACP `elicitation/create` JSON Schema (`requestedSchema`) into
 * OpenCode `session.form.create` fields plus descriptors for mapping user
 * answers back into ACP `elicitation` content.
 */
export function parseElicitationSchema(
  requestedSchema: any,
  fallbackQuestions?: readonly NormalizedAskQuestion[],
): ParsedElicitationForm {
  const rawProps = requestedSchema?.properties
  if (!rawProps || typeof rawProps !== "object" || Array.isArray(rawProps)) {
    return { fields: [], descriptors: [], questions: [] }
  }

  const entries = Object.entries(rawProps as Record<string, any>)
  const propMap = new Map(entries)
  const requiredKeys = new Set<string>(
    Array.isArray(requestedSchema?.required)
      ? requestedSchema.required.filter((k: unknown): k is string => typeof k === "string")
      : [],
  )
  const skippedOtherKeys = new Set<string>()
  const otherKeysByBase = new Map<string, string>()

  for (const [propKey] of entries) {
    if (skippedOtherKeys.has(propKey)) continue
    const otherKey = hasCompanionOtherProperty(propKey, propMap)
    if (otherKey) {
      skippedOtherKeys.add(otherKey)
      otherKeysByBase.set(propKey, otherKey)
    }
  }

  const fields: OpenCodeFormField[] = []
  const descriptors: ElicitationFieldDescriptor[] = []
  const questions: NormalizedAskQuestion[] = []

  for (const [propKey, propSchema] of entries) {
    if (skippedOtherKeys.has(propKey)) continue
    if (!propSchema || typeof propSchema !== "object") continue

    const qMatch = /^q(\d+)$/.exec(propKey)
    const fallbackQ = qMatch ? fallbackQuestions?.[Number(qMatch[1]) - 1] : undefined
    const title =
      typeof propSchema.title === "string" && propSchema.title.trim()
        ? propSchema.title.trim()
        : (fallbackQ?.question ?? propKey)
    const description =
      typeof propSchema.description === "string" && propSchema.description.trim()
        ? propSchema.description.trim()
        : undefined
    const header = fallbackQ?.header?.trim() || undefined

    const isArray = propSchema.type === "array"
    const options = isArray ? extractSchemaOptions(propSchema.items) : extractSchemaOptions(propSchema)
    const valueType = isArray ? asScalarType(propSchema.items?.type) : asScalarType(propSchema.type)

    let kind: ElicitationFieldKind
    if (isArray) {
      kind = options.length > 0 ? "multi_select" : "freeform_array"
    } else if (options.length > 0) {
      kind = "single_select"
    } else if (propSchema.type === "boolean") {
      kind = "boolean"
    } else if (propSchema.type === "integer") {
      kind = "integer"
    } else if (propSchema.type === "number") {
      kind = "number"
    } else {
      kind = "string"
    }

    const fieldOptions: OpenCodeFormFieldOption[] = options.map((opt) => ({
      value: opt.title,
      label: opt.title,
    }))
    const key = `q${descriptors.length}`
    const fieldTitle = header ?? title
    const fieldDesc = header ? title : description
    const requiredProp = requiredKeys.has(propKey) ? { required: true as const } : {}
    const otherPropKey = otherKeysByBase.get(propKey)

    let field: OpenCodeFormField
    if (kind === "boolean") {
      field = {
        key,
        title: fieldTitle,
        ...(fieldDesc ? { description: fieldDesc } : {}),
        ...requiredProp,
        type: "boolean",
        ...(typeof propSchema.default === "boolean" ? { default: propSchema.default } : {}),
      }
    } else if (kind === "number" || kind === "integer") {
      const minVal = asFiniteNumber(propSchema.minimum)
      const maxVal = asFiniteNumber(propSchema.maximum)
      const defVal = asFiniteNumber(propSchema.default)
      field = {
        key,
        title: fieldTitle,
        ...(fieldDesc ? { description: fieldDesc } : {}),
        ...requiredProp,
        type: kind,
        ...(minVal !== undefined ? { minimum: minVal } : {}),
        ...(maxVal !== undefined ? { maximum: maxVal } : {}),
        // Integer defaults must be safe integers, matching parseScalarAnswer;
        // fractional integer defaults are dropped instead of forwarded.
        ...(defVal !== undefined && (kind !== "integer" || Number.isSafeInteger(defVal))
          ? { default: defVal }
          : {}),
      }
    } else if (kind === "multi_select") {
      // Host option values are titles, so map const defaults to titles.
      const multiDefault = Array.isArray(propSchema.default)
        ? propSchema.default
            .filter((v: unknown): v is string => typeof v === "string")
            .map((v: string) => options.find((opt) => opt.constValue === v)?.title ?? v)
        : []
      field = {
        key,
        title: fieldTitle,
        ...(fieldDesc ? { description: fieldDesc } : {}),
        ...requiredProp,
        type: "multiselect",
        options: fieldOptions,
        ...(otherPropKey ? { custom: true as const } : {}),
        ...(multiDefault.length > 0 ? { default: multiDefault } : {}),
      }
    } else {
      // String default, likewise mapped from const to title for selects.
      // Freeform arrays carry array defaults, which the string field cannot.
      const stringDefault =
        kind !== "freeform_array" && typeof propSchema.default === "string"
          ? (options.find((opt) => opt.constValue === propSchema.default)?.title ?? propSchema.default)
          : undefined
      field = {
        key,
        title: fieldTitle,
        ...(fieldDesc ? { description: fieldDesc } : {}),
        ...requiredProp,
        type: "string",
        // Reachable exactly for single_select (kind selection above routes
        // every options-bearing non-array property there); string/freeform
        // kinds carry no options by construction.
        ...(kind === "single_select" ? { options: fieldOptions } : {}),
        ...(kind === "single_select" && otherPropKey ? { custom: true as const } : {}),
        ...(stringDefault !== undefined ? { default: stringDefault } : {}),
      }
    }

    fields.push(field)
    descriptors.push({
      field,
      propKey,
      ...(otherPropKey ? { otherPropKey } : {}),
      kind,
      ...(valueType ? { valueType } : {}),
      options,
    })
    questions.push({
      question: title,
      ...(header ? { header } : {}),
      options: options.map((opt) => opt.title),
      isMultiSelect: kind === "multi_select" || kind === "freeform_array",
    })
  }

  return { fields, descriptors, questions }
}

/**
 * Convert submitted OpenCode form answers into both the structured ACP
 * `elicitation/create` `content` payload and human-readable display answers
 * for OpenChamber's Q&A tool summary.
 */
export function buildElicitationContent(
  form: ParsedElicitationForm,
  rawAnswer: Record<string, unknown> | undefined,
): { content: Record<string, unknown>; answers: string[][] } {
  const content: Record<string, unknown> = {}
  const answers: string[][] = []

  for (const desc of form.descriptors) {
    const rawVal = rawAnswer?.[desc.field.key]
    if (desc.kind === "freeform_array") {
      // No delimiter splitting for string items: a single string answer
      // containing a comma is one item, not several. Typed items cannot
      // contain commas, so a comma-joined typed answer (hosts present typed
      // arrays as one string field) is split unambiguously instead.
      const rawItems =
        desc.valueType && desc.valueType !== "string" && typeof rawVal === "string" && rawVal.includes(",")
          ? rawVal.split(",").map((s) => s.trim()).filter((s) => s.length > 0)
          : normalizeAnswerValues(rawVal)
      const parsedValues: ElicitationScalarValue[] = []
      const displayLabels: string[] = []
      for (const item of rawItems) {
        if (desc.valueType && desc.valueType !== "string") {
          const parsed = parseScalarAnswer(item, desc.valueType)
          if (!parsed) continue
          parsedValues.push(parsed.value)
          displayLabels.push(parsed.display)
        } else {
          parsedValues.push(item)
          displayLabels.push(item)
        }
      }
      if (parsedValues.length > 0) {
        content[desc.propKey] = parsedValues
      }
      answers.push(displayLabels)
      continue
    }

    // Custom ("other") answers arrive as unmatched values inside this field's
    // own answer (the observed host behavior) and are routed to `*_other`
    // content when a companion exists. There is no separate other-field answer
    // channel: form answers are keyed by field key (q0, q1, ...), never by the
    // ACP property key (q1_other).
    const values = normalizeAnswerValues(rawVal)

    if (desc.kind === "multi_select") {
      const matchedConsts: ElicitationConstValue[] = []
      const seenConsts = new Set<ElicitationConstValue>()
      const customTexts: string[] = []
      const displayLabels: string[] = []

      for (const val of values) {
        const matched = matchElicitationOption(val, desc.options)
        if (matched) {
          if (!seenConsts.has(matched.constValue)) {
            seenConsts.add(matched.constValue)
            matchedConsts.push(matched.constValue)
            displayLabels.push(matched.title)
          }
        } else {
          customTexts.push(val)
          displayLabels.push(val)
        }
      }

      if (desc.otherPropKey) {
        if (matchedConsts.length > 0) {
          content[desc.propKey] = matchedConsts
        }
        if (customTexts.length > 0) {
          content[desc.otherPropKey] = customTexts.join(", ")
        }
      } else {
        const combined = [...matchedConsts, ...customTexts]
        if (combined.length > 0) {
          content[desc.propKey] = combined
        }
      }
      answers.push(displayLabels)
      continue
    }

    if (desc.kind === "single_select") {
      // Dedupe like the multi-select branch (seenConsts): a duplicated title
      // is one selection, not a selection plus spurious *_other text.
      const uniqueValues = [...new Set(values)]
      if (uniqueValues.length === 0) {
        answers.push([])
        continue
      }
      const first = uniqueValues[0]!
      const matched = matchElicitationOption(first, desc.options)
      const extraCustom = uniqueValues.slice(1)
      if (matched && extraCustom.length === 0) {
        content[desc.propKey] = matched.constValue
        answers.push([matched.title])
      } else if (matched && desc.otherPropKey) {
        content[desc.propKey] = matched.constValue
        content[desc.otherPropKey] = extraCustom.join(", ")
        answers.push([matched.title, ...extraCustom])
      } else {
        // Unmatched, or matched with extra values and no `*_other` companion
        // to carry them: pass the joined text through plainly instead of
        // silently dropping the extras.
        const allCustom = uniqueValues.join(", ")
        if (!matched && desc.otherPropKey) {
          content[desc.otherPropKey] = allCustom
        } else {
          content[desc.propKey] = allCustom
        }
        answers.push([allCustom])
      }
      continue
    }

    const parsedScalar = parseScalarAnswer(rawVal, desc.kind)
    if (!parsedScalar) {
      answers.push([])
      continue
    }
    content[desc.propKey] = parsedScalar.value
    answers.push([parsedScalar.display])
  }

  return { content, answers }
}

/**
 * Format answered questions into OpenCode/OpenChamber's expected Q&A
 * tool-result summary string.
 */
export function formatOpenCodeQuestionResult(
  questions: readonly NormalizedAskQuestion[],
  answers: readonly string[][],
): string {
  const clean = (s: string) => s.replaceAll('"', "'")
  const pairs = questions
    .map((q, idx) => {
      const answerText = (answers[idx] ?? []).join(", ").trim() || "Unanswered"
      return `"${clean(q.question)}"="${clean(answerText)}"`
    })
    .join(", ")
  return `User has answered your questions: ${pairs}. You can now continue with the user's answers in mind.`
}
