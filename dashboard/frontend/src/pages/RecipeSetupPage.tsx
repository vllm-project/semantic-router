import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion } from 'framer-motion'
import { ArrowLeft, ArrowRight, Check, Loader2, Power } from 'lucide-react'

import AuthBackdrop from '../components/AuthBackdrop'
import { useSetup } from '../contexts/SetupContext'
import type {
  RecipeSetupActivateResponse,
  RecipeSetupConnectInfo,
  RecipeSetupView,
  SetupReadiness,
} from '../types/recipeSetup'
import { Alert, Button, Progress, StatusDot, cn } from '../ui'
import {
  RecipeSetupError,
  activateRecipeSetup,
  getRecipeSetup,
  testRecipeSetupModels,
} from '../utils/recipeSetupApi'
import {
  RecipeSetupActivatePanel,
  RecipeSetupConnectPanel,
  RecipeSetupConnectionsPanel,
  RecipeSetupOverviewPanel,
  RecipeSetupRoutingPanel,
} from './RecipeSetupPanels'
import { RecipeSetupModelsPanel } from './RecipeSetupModels'
import { RECIPE_SETUP_STEPS, completedSteps, type RecipeSetupStep } from './recipeSetupSupport'

const STEP_DESCRIPTIONS: Record<RecipeSetupStep, string> = {
  0: 'The recipe your link picked. The Router already runs it; its models are waiting for you.',
  1: 'Add each place your models come from once: a provider, a gateway, or vLLM or Ollama on your machines.',
  2: 'Keep or replace the recommended model of each level. Every decision needs one live model.',
  3: 'See which decision and step a prompt gets, and why. No model is called.',
  4: 'Activating needs a live model for every decision that calls one. It retests them and hot-reloads the Router.',
  5: 'The Router serves the recipe. Point your agent at it.',
}

/** The setup of a recipe started with `vllm-sr serve --recipe`. */
export default function RecipeSetupPage() {
  const navigate = useNavigate()
  const { refreshSetupState } = useSetup()
  const [view, setView] = useState<RecipeSetupView | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [step, setStep] = useState<RecipeSetupStep>(0)
  const [furthest, setFurthest] = useState(0)
  const [testing, setTesting] = useState<string[] | null>(null)
  const [activating, setActivating] = useState(false)
  const [refusal, setRefusal] = useState<SetupReadiness | null>(null)
  const [activated, setActivated] = useState<RecipeSetupActivateResponse | null>(null)
  const [focusGroup, setFocusGroup] = useState<string | null>(null)
  const [leaving, setLeaving] = useState(false)
  const mounted = useRef(true)

  const load = useCallback(async () => {
    try {
      setLoadError(null)
      const next = await getRecipeSetup()
      if (mounted.current) setView(next)
    } catch (error) {
      if (mounted.current)
        setLoadError(
          error instanceof Error ? error.message : 'The recipe setup could not be loaded.',
        )
    }
  }, [])

  useEffect(() => {
    mounted.current = true
    void load()
    return () => {
      mounted.current = false
    }
  }, [load])

  /** Runs a mutation that answers with the view, and shows its error in place. */
  const apply = useCallback(
    async <T extends RecipeSetupView>(action: () => Promise<T>): Promise<T | null> => {
      setActionError(null)
      try {
        const next = await action()
        if (mounted.current) setView(next)
        return next
      } catch (error) {
        if (mounted.current)
          setActionError(error instanceof Error ? error.message : 'The request failed.')
        return null
      }
    },
    [],
  )

  const test = useCallback(
    async (slots: string[] = []) => {
      setTesting(slots)
      await apply(() => testRecipeSetupModels(slots))
      if (mounted.current) setTesting(null)
    },
    [apply],
  )

  const activate = async () => {
    setActivating(true)
    setActionError(null)
    setRefusal(null)
    try {
      const response = await activateRecipeSetup()
      if (!mounted.current) return
      setActivated(response)
      setStep(5)
      setFurthest(5)
    } catch (error) {
      if (!mounted.current) return
      if (error instanceof RecipeSetupError && error.readiness) {
        setRefusal(error.readiness)
        setView((current) =>
          current ? { ...current, readiness: error.readiness as SetupReadiness } : current,
        )
      }
      setActionError(error instanceof Error ? error.message : 'Activation failed.')
    } finally {
      if (mounted.current) setActivating(false)
    }
  }

  const leave = async () => {
    setLeaving(true)
    await refreshSetupState()
    navigate('/', { replace: true })
  }

  if (!view) {
    return (
      <AuthBackdrop workspace>
        <div className="w-full max-w-md self-start rounded-2xl border border-border bg-card/95 p-8 text-center shadow-xl md:mt-[12vh]">
          {loadError ? (
            <Alert tone="danger" title="The recipe setup could not be loaded">
              {loadError}
              <div className="mt-3">
                <Button size="sm" variant="outline" onClick={() => void load()}>
                  Try again
                </Button>
              </div>
            </Alert>
          ) : (
            <p className="flex items-center justify-center gap-2 text-sm text-muted-foreground">
              <Loader2 className="size-4 animate-spin" /> Loading the recipe…
            </p>
          )}
        </div>
      </AuthBackdrop>
    )
  }

  const { readiness, document } = view
  const finished = activated !== null
  const percent = finished
    ? 100
    : readiness.total
      ? Math.round((readiness.ready / readiness.total) * 100)
      : 0
  const connectInfo: RecipeSetupConnectInfo | null = activated?.connect ?? null
  const goTo = (next: RecipeSetupStep) => {
    if (finished && next !== 5) return
    if (next === 5 && !finished) return
    setActionError(null)
    setStep(next)
    setFurthest((current) => Math.max(current, next))
  }
  const fixGroup = (groupId: string) => {
    setFocusGroup(groupId)
    goTo(2)
  }
  // A draft with sources and bound models was set up past its first steps, also before a reload.
  const completed = completedSteps({
    finished,
    furthest: Math.max(
      furthest,
      step,
      view.connections.length ? 2 : 0,
      readiness.can_activate ? 3 : 0,
    ),
    connections: view.connections.length,
    canActivate: readiness.can_activate,
  })

  return (
    <AuthBackdrop workspace>
      <motion.div
        initial={{ opacity: 0, y: 12, scale: 0.985 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
        className="grid w-full max-w-[1240px] grid-cols-1 overflow-hidden rounded-2xl border border-border bg-card/95 shadow-xl backdrop-blur-xl md:h-full md:grid-cols-[272px_minmax(0,1fr)]"
        data-testid="recipe-setup"
      >
        <aside className="hidden min-h-0 flex-col border-r border-border bg-surface-subtle/70 p-5 md:flex">
          <span className="px-1 text-xs font-medium text-subtle-foreground">Recipe setup</span>
          <h1 className="mt-1 px-1 text-[17px] font-semibold tracking-[-0.02em]">
            {document.recipe.title}
          </h1>
          <p className="px-1 text-xs text-muted-foreground">
            {document.recipe.version} ·{' '}
            {document.styles.find((style) => style.id === view.style)?.title ?? view.style}
          </p>
          <div className="mt-5 px-1">
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <span className="text-muted-foreground">
                {finished ? 'Active' : `${readiness.ready} of ${readiness.total} decisions ready`}
              </span>
              <span className="font-medium tabular text-foreground/80">{percent}%</span>
            </div>
            <Progress
              value={percent}
              tone={finished || readiness.can_activate ? 'success' : 'brand'}
              aria-label="Decisions ready"
            />
          </div>
          <nav aria-label="Recipe setup steps" className="mt-5">
            <ol className="flex flex-col gap-0.5">
              {RECIPE_SETUP_STEPS.map((label, index) => {
                const stepIndex = index as RecipeSetupStep
                const active = step === stepIndex
                const done = completed[index]
                const locked = finished ? stepIndex !== 5 : stepIndex === 5
                return (
                  <li key={label}>
                    <button
                      type="button"
                      disabled={locked}
                      aria-current={active ? 'step' : undefined}
                      data-state={done ? 'complete' : active ? 'current' : 'upcoming'}
                      onClick={() => goTo(stepIndex)}
                      className={cn(
                        'flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-left text-sm outline-none transition-colors focus-visible:ring-[3px] focus-visible:ring-ring/40 disabled:opacity-60 enabled:hover:bg-accent/50',
                        active && 'bg-surface shadow-xs ring-1 ring-border dark:bg-accent',
                      )}
                    >
                      <span
                        className={cn(
                          'grid size-6 shrink-0 place-items-center rounded-full border text-[11px] font-semibold tabular',
                          done
                            ? 'border-transparent bg-success text-white'
                            : active
                              ? 'border-primary text-primary'
                              : 'border-border text-muted-foreground',
                        )}
                      >
                        {done ? <Check className="size-3.5" /> : index + 1}
                      </span>
                      <span className="flex-1 font-medium">{label}</span>
                      {stepIndex === 2 && !finished ? (
                        <span className="text-xs tabular text-muted-foreground">
                          {readiness.ready}/{readiness.total}
                        </span>
                      ) : null}
                    </button>
                  </li>
                )
              })}
            </ol>
          </nav>
          <div className="mt-auto rounded-xl border border-border bg-surface px-3 py-2.5">
            <span className="flex items-center gap-2 text-xs font-medium">
              <StatusDot tone={finished ? 'success' : 'info'} pulse={!finished} />
              {finished ? 'Routing live traffic' : 'Router up, waiting for models'}
            </span>
            <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
              {finished
                ? 'Change anything later in the Dashboard.'
                : 'Requests are refused until you activate. Routing previews work now.'}
            </p>
          </div>
        </aside>

        <section className="flex min-h-0 min-w-0 flex-col">
          <header className="shrink-0 border-b border-border px-6 pb-4 pt-6 sm:px-8">
            <h2 className="text-lg font-semibold tracking-[-0.02em]">{RECIPE_SETUP_STEPS[step]}</h2>
            <p className="mt-1 min-h-10 max-w-2xl text-[13px] leading-5 text-muted-foreground">
              {STEP_DESCRIPTIONS[step]}
            </p>
          </header>
          <div
            className="min-h-0 flex-1 overflow-y-auto px-6 py-5 sm:px-8"
            id={`recipe-setup-step-${step}`}
          >
            {actionError ? (
              <Alert tone="danger" className="mb-4" title="That didn't work">
                {actionError}
              </Alert>
            ) : null}
            {step === 0 ? (
              <RecipeSetupOverviewPanel
                view={view}
                apply={apply}
                onNext={() => goTo(1)}
                onTryRouting={() => goTo(3)}
              />
            ) : step === 1 ? (
              <RecipeSetupConnectionsPanel
                view={view}
                apply={apply}
                test={test}
                testing={testing}
                onModels={() => goTo(2)}
              />
            ) : step === 2 ? (
              <RecipeSetupModelsPanel
                view={view}
                apply={apply}
                test={test}
                testing={testing}
                focusGroup={focusGroup}
                onFocusHandled={() => setFocusGroup(null)}
                onAddConnection={() => goTo(1)}
              />
            ) : step === 3 ? (
              <RecipeSetupRoutingPanel view={view} />
            ) : step === 4 ? (
              <RecipeSetupActivatePanel
                view={view}
                refusal={refusal}
                activating={activating}
                onFix={fixGroup}
              />
            ) : connectInfo ? (
              <RecipeSetupConnectPanel
                info={connectInfo}
                message={activated?.message}
                warnings={activated?.warnings}
              />
            ) : null}
          </div>
          <footer
            className="sticky bottom-0 z-10 flex shrink-0 items-center gap-3 border-t border-border bg-card/95 px-6 py-3 backdrop-blur-xl sm:px-8 md:static md:bg-surface-subtle/60"
            data-testid="recipe-setup-footer"
          >
            {finished ? (
              <Button className="ml-auto" onClick={() => void leave()} disabled={leaving}>
                Open the Dashboard
                <ArrowRight />
              </Button>
            ) : (
              <>
                <Button
                  variant="ghost"
                  onClick={() => goTo((step - 1) as RecipeSetupStep)}
                  disabled={step === 0}
                >
                  <ArrowLeft />
                  Back
                </Button>
                {step < 4 ? (
                  <Button className="ml-auto" onClick={() => goTo((step + 1) as RecipeSetupStep)}>
                    Continue
                    <ArrowRight />
                  </Button>
                ) : (
                  <Button
                    className="ml-auto"
                    onClick={() => void activate()}
                    disabled={activating || !readiness.can_activate}
                    data-testid="recipe-setup-activate"
                  >
                    {activating ? <Loader2 className="animate-spin" /> : <Power />}
                    {activating ? 'Retesting and activating…' : 'Activate router'}
                  </Button>
                )}
              </>
            )}
          </footer>
        </section>
      </motion.div>
    </AuthBackdrop>
  )
}
