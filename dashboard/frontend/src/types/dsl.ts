/**
 * TypeScript types for DSL WASM bridge.
 * These match the JSON structures returned by the Go WASM functions:
 *   signalCompile, signalValidate, signalDecompile, signalFormat, signalParseAST
 */

import type { RouterConfigWarning } from '../utils/configSaveWarnings'
import type { EntrypointClientAuth } from './config'

// ---------- Diagnostics ----------

export type DiagLevel = 'error' | 'warning' | 'constraint'

/**
 * The source text a quick fix replaces. The offsets index the source string that was sent to the
 * compiler: start is the first replaced UTF-16 code unit, and end the first one behind them.
 */
export interface QuickFixTarget {
  start: number
  end: number
  text: string
}

export interface QuickFix {
  description: string
  newText: string
  /** Absent when no single edit carries the fix out: it is advice and cannot be applied. */
  target?: QuickFixTarget
}

export interface Diagnostic {
  level: DiagLevel
  message: string
  line: number
  column: number
  fixes?: QuickFix[]
}

// ---------- Symbol Table (for context-aware completion) ----------

export interface SymbolInfo {
  name: string
  type: string
}

export interface SymbolTable {
  signals: SymbolInfo[]
  models: string[]
  plugins: string[]
  routes: string[]
}

// ---------- AST Types (for Visual Builder) ----------

export interface ASTPosition {
  Line: number
  Column: number
}

export type DSLFieldScalar = string | number | boolean | null
export type DSLFieldValue = DSLFieldScalar | DSLFieldObject | DSLFieldValue[]
export interface DSLFieldObject {
  [key: string]: DSLFieldValue | undefined
}

/** Boolean expression node — discriminated union via "type" field */
export type BoolExprNode =
  | { type: 'and'; left: BoolExprNode; right: BoolExprNode; pos: ASTPosition }
  | { type: 'or'; left: BoolExprNode; right: BoolExprNode; pos: ASTPosition }
  | { type: 'not'; expr: BoolExprNode; pos: ASTPosition }
  | {
      type: 'signal_ref'
      signalType: string
      signalName: string
      /** Condition qualifiers written in the reference, such as label or predicate. */
      fields?: DSLFieldObject
      pos: ASTPosition
    }

export interface ASTSignalDecl {
  signalType: string
  name: string
  fields: DSLFieldObject
  pos: ASTPosition
}

export interface ASTProjectionPartitionDecl {
  name: string
  semantics?: string
  temperature?: number
  members: string[]
  default?: string
  pos: ASTPosition
}

export interface ASTProjectionScoreInput {
  signalType: string
  signalName: string
  weight: number
  valueSource?: string
  match?: number
  miss?: number
}

export interface ASTProjectionScoreDecl {
  name: string
  method?: string
  inputs?: ASTProjectionScoreInput[]
  pos: ASTPosition
}

export interface ASTProjectionMappingCalibration {
  method?: string
  slope?: number
}

export interface ASTProjectionMappingOutput {
  name: string
  lt?: number
  lte?: number
  gt?: number
  gte?: number
}

export interface ASTProjectionMappingDecl {
  name: string
  source?: string
  method?: string
  calibration?: ASTProjectionMappingCalibration
  outputs?: ASTProjectionMappingOutput[]
  pos: ASTPosition
}

export interface ASTModelRef {
  model: string
  reasoning?: boolean
  effort?: string
  mode?: string
  lora?: string
  paramSize?: string
  weight?: number
  reasoningFamily?: string
  pos: ASTPosition
}

export interface ASTAlgoSpec {
  algoType: string
  fields: DSLFieldObject
  pos: ASTPosition
}

export interface ASTPluginRef {
  name: string
  fields?: DSLFieldObject
  pos: ASTPosition
}

export interface ASTRouteDecl {
  name: string
  description?: string
  priority: number
  tier?: number
  when: BoolExprNode | null
  models: ASTModelRef[]
  algorithm?: ASTAlgoSpec
  plugins: ASTPluginRef[]
  pos: ASTPosition
}

export interface ASTModelDecl {
  name: string
  fields: DSLFieldObject
  pos: ASTPosition
}

export interface ASTPluginDecl {
  name: string
  pluginType: string
  fields: DSLFieldObject
  pos: ASTPosition
}

export interface ASTTestEntryDecl {
  query: string
  routeName: string
  pos: ASTPosition
}

export interface ASTTestBlockDecl {
  name: string
  entries: ASTTestEntryDecl[]
  pos: ASTPosition
}

export interface ASTEntrypointDecl {
  clientAuth?: EntrypointClientAuth
  reviewModel?: string
  memoryModel?: string
  allowLossyTranslation?: string[]
  reasoningEffortPolicy?: 'always' | 'when_client_unset' | 'never'
  modelNames: string[]
  recipe: string
  pos: ASTPosition
}

export interface ASTRecipeDecl {
  name: string
  description?: string
  program: ASTProgram
  pos: ASTPosition
}

export interface ASTProgram {
  sessionNamespace?: string
  candidateRequirements?: { capabilities?: 'declared'; context?: 'known_limits' }
  modelBindings?: Record<string, Record<string, string>>
  strategy?: string
  entrypoints?: ASTEntrypointDecl[]
  recipes?: ASTRecipeDecl[]
  signals: ASTSignalDecl[]
  projectionPartitions?: ASTProjectionPartitionDecl[]
  projectionScores?: ASTProjectionScoreDecl[]
  projectionMappings?: ASTProjectionMappingDecl[]
  routes: ASTRouteDecl[]
  models?: ASTModelDecl[]
  plugins: ASTPluginDecl[]
  testBlocks?: ASTTestBlockDecl[]
}

// ---------- WASM Result Types ----------

export interface CompileResult {
  yaml: string
  crd?: string
  diagnostics: Diagnostic[]
  ast?: ASTProgram
  error?: string
}

export interface ValidateResult {
  diagnostics: Diagnostic[]
  errorCount: number
  symbols?: SymbolTable
  error?: string
}

export interface ParseASTResult {
  ast?: ASTProgram
  diagnostics: Diagnostic[]
  symbols?: SymbolTable
  errorCount: number
  error?: string
}

/** The configuration a server-side editor view was built from. */
export interface ActiveDSLSource {
  hash: string
  bytes: number
}

/** The active configuration as the editor opens it, built on the server. */
export interface ActiveDSLView extends ParseASTResult {
  dsl: string
  source: ActiveDSLSource
  readonly: boolean
  /** Fields of a newer Router's config this Dashboard does not know; the view leaves them out and is read-only. */
  unknown_fields?: string[]
}

/** The compile of the active configuration's DSL. */
export interface ActiveDSLCompiled extends CompileResult {
  source: ActiveDSLSource
}

export interface DecompileResult {
  dsl: string
  error?: string
}

export interface FormatResult {
  dsl: string
  error?: string
}

// ---------- Deploy Types ----------

export type DeployStep =
  | 'compiling'
  | 'validating'
  | 'backing_up'
  | 'writing'
  | 'reloading'
  | 'done'
  | 'error'

export interface DeployProgress {
  step: DeployStep
  message: string
}

/** How a saved deployment reached the running Router. */
export type DeployOutcome = 'reloaded' | 'reload-unknown' | 'restart-required' | 'persisted'

export interface DeployResult {
  status: 'success' | 'error'
  version?: string
  message: string
  outcome?: DeployOutcome
  /** The Router's warnings about the deployed configuration. */
  warnings?: RouterConfigWarning[]
}

export interface ConfigVersion {
  version: string
  timestamp: string
  source: string
  filename: string
}

// ---------- Editor State ----------

export type EditorMode = 'dsl' | 'visual'

// ---------- WASM Bridge Interface ----------

export interface WasmBridge {
  /** Whether the WASM module is loaded */
  ready: boolean
  /** Load and initialize the WASM module */
  init(): Promise<void>
  /** Compile DSL → YAML + CRD + AST + diagnostics */
  compile(dsl: string): CompileResult
  /** Validate DSL (fast, no compile) */
  validate(dsl: string): ValidateResult
  /** Parse DSL → AST + diagnostics + symbols (no compile, for Visual Builder) */
  parseAST(dsl: string): ParseASTResult
  /** Decompile YAML → DSL */
  decompile(yaml: string): DecompileResult
  /** Format DSL source */
  format(dsl: string): FormatResult
}
