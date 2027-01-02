import type { RouteInput } from '@/lib/dslMutations'
import type {
  ASTProgram,
  ConfigVersion,
  DeployResult,
  DeployStep,
  Diagnostic,
  EditorMode,
  SymbolTable,
  DSLFieldObject,
} from '@/types/dsl'

interface DSLState {
  // --- Editor content ---
  dslSource: string
  /** Full canonical YAML rendered from the imported base plus compiled DSL-owned scopes. */
  renderedYamlOutput: string
  /** DSL compiler fragment used as the deploy payload. */
  yamlOutput: string
  crdOutput: string
  diagnostics: Diagnostic[]
  /** The source the diagnostics were reported for; a quick fix only applies to that text. */
  diagnosticsSource: string
  symbols: SymbolTable | null
  /** Parsed AST from last successful parse (for Visual Builder) */
  ast: ASTProgram | null
  baseConfigYaml: string
  /** Set when baseConfigYaml was loaded from the Router rather than imported. */
  baseConfigFromRouter: boolean
  /** The hash of the active configuration the draft was loaded from, or ''. */
  activeConfigHash: string
  /** Fields of the active config this Dashboard does not know, which the loaded draft leaves out. */
  activeUnknownFields: string[]

  // --- Runtime ---
  compilerReady: boolean
  compilerError: string | null
  loading: boolean
  compileError: string | null

  // --- UI ---
  mode: EditorMode
  /** Whether compiled outputs are stale relative to the current source. */
  dirty: boolean
  /** DSL source snapshot taken at the last load, import, reset, or successful deploy.
   * The unsaved signal is derived: dslSource !== savedSource. */
  savedSource: string
  lastCompileAt: number | null

  // --- Deploy ---
  deploying: boolean
  deployStep: DeployStep | null
  deployResult: DeployResult | null
  showDeployConfirm: boolean
  configVersions: ConfigVersion[]

  // --- Deploy Preview (diff) ---
  deployPreviewCurrent: string
  deployPreviewMerged: string
  deployPreviewLoading: boolean
  deployPreviewError: string | null
}

/**
 * What a Builder mutation did to the DSL source. A mutation whose target is not in the source
 * leaves it as written, and so does saving a form without changes; only the first is a failure.
 */
export type DslMutationOutcome = 'applied' | 'unchanged' | 'not-found'

interface DSLActions {
  /** Initialize DSL compiler. Called when an authoring page mounts. */
  initCompiler(): Promise<void>

  /** Update DSL source (e.g., on editor keystroke). Triggers debounced validation. */
  setDslSource(source: string): void

  /** Run full compile: DSL → YAML + CRD + diagnostics. */
  compile(): Promise<void>

  /** Validate only (faster than compile, for real-time feedback). */
  validate(): Promise<void>

  /** Parse DSL → AST + diagnostics + symbols (for Visual Builder). */
  parseAST(): Promise<void>

  /** Decompile YAML → DSL-owned scopes, throwing the compiler's error on failure. */
  decompile(yaml: string): Promise<string>

  /** Format the current DSL source. */
  format(): Promise<void>

  /** Switch editor mode. */
  setMode(mode: EditorMode): void

  /** Reset editor state to initial values. */
  reset(): void

  /** Cancel page-owned reads/compiler work without discarding the draft. */
  pauseEditorWork(): void

  /** Load DSL source without preserving an imported full-config deploy base. */
  loadDsl(source: string): void

  /** Load YAML and decompile its complete DSL-owned surface. */
  importYaml(yaml: string, fromRouter?: boolean): Promise<void>

  /** Fetch current router YAML and decompile its complete DSL-owned surface. */
  loadFromRouter(): Promise<void>

  /** Update a model's fields in DSL source text, then re-parse AST. */
  mutateModel(name: string, fields: DSLFieldObject): DslMutationOutcome

  /** Add a new model to DSL source text, then re-parse AST. */
  addModel(name: string, fields: DSLFieldObject): void

  /** Delete a model from DSL source text, then re-parse AST. */
  deleteModel(name: string): DslMutationOutcome

  /** Update a signal's fields in DSL source text, then re-parse AST. */
  mutateSignal(signalType: string, name: string, fields: DSLFieldObject): void

  /** Add a new signal to DSL source text, then re-parse AST. */
  addSignal(signalType: string, name: string, fields: DSLFieldObject): void

  /** Delete a signal from DSL source text, then re-parse AST. */
  deleteSignal(signalType: string, name: string): void

  /** Update a projection partition declaration's fields, then re-parse AST. */
  mutateProjectionPartition(name: string, fields: DSLFieldObject): void

  /** Add a new projection partition declaration, then re-parse AST. */
  addProjectionPartition(name: string, fields: DSLFieldObject): void

  /** Delete a projection partition declaration, then re-parse AST. */
  deleteProjectionPartition(name: string): void

  /** Update a projection score declaration, then re-parse AST. */
  mutateProjectionScore(name: string, fields: DSLFieldObject): void

  /** Add a new projection score declaration, then re-parse AST. */
  addProjectionScore(name: string, fields: DSLFieldObject): void

  /** Delete a projection score declaration, then re-parse AST. */
  deleteProjectionScore(name: string): void

  /** Update a projection mapping declaration, then re-parse AST. */
  mutateProjectionMapping(name: string, fields: DSLFieldObject): void

  /** Add a new projection mapping declaration, then re-parse AST. */
  addProjectionMapping(name: string, fields: DSLFieldObject): void

  /** Delete a projection mapping declaration, then re-parse AST. */
  deleteProjectionMapping(name: string): void

  /** Update a plugin declaration's fields, then re-parse AST. */
  mutatePlugin(name: string, pluginType: string, fields: DSLFieldObject): void

  /** Add a new plugin declaration, then re-parse AST. */
  addPlugin(name: string, pluginType: string, fields: DSLFieldObject): void

  /** Delete a plugin declaration, then re-parse AST. */
  deletePlugin(name: string, pluginType: string): void

  /** Delete a route declaration, then re-parse AST. */
  deleteRoute(name: string): void

  /** Update a route declaration, then re-parse AST. */
  mutateRoute(name: string, input: RouteInput): void

  /** Add a new route, then re-parse AST. */
  addRoute(name: string, input: RouteInput): void

  /** Show deploy confirmation dialog. Compiles first if needed. Fetches preview diff. */
  requestDeploy(): Promise<void>

  /** Execute the deploy (called after user confirms). */
  executeDeploy(): Promise<void>

  /** Cancel/dismiss deploy dialog. */
  dismissDeploy(): void

  /** Rollback to a specific version. */
  rollback(version: string): Promise<void>

  /** Fetch available config versions. */
  fetchVersions(): Promise<void>
}

type DSLStore = DSLState & DSLActions

export type { DSLActions, DSLState, DSLStore }
