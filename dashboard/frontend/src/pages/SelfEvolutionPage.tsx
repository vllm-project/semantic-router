import React, { useCallback, useEffect, useState } from 'react'
import {
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  Sparkles,
  Square,
  Zap,
} from 'lucide-react'
import {
  Alert,
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  EmptyState,
  Input,
  Label,
  PageContainer,
  PageHeader,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  Skeleton,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  cn,
  toast,
} from '../ui'
import { useAuthUser } from '../contexts/AuthContext'
import { useReadonly } from '../contexts/ReadonlyContext'
import { canDeployConfig, canWriteConfig } from '../utils/accessControl'
import { withBasePath } from '../utils/basePath'

export interface RSIPresetInfo {
  id: string
  label: string
  description: string
}

export interface RSIIntentDTO {
  name: string
  preset: string
  autonomy_mode: string
  min_quality?: number
  max_cost_per_1k?: number
  max_p95_ms?: number
  max_error_rate?: number
  decision_backend: string
  decision_model?: string
  decision_url?: string
  explore_rate: number
  live_canary: boolean
  proposer: string
}

export interface RSILoopState {
  running: boolean
  pid?: number
  every_seconds?: number
  started_at?: string
  last_error?: string
  last_output?: string
}

export interface RSIActiveVersion {
  id: string
  parent_id?: string
  candidate_id?: string
  config_digest?: string
  traffic_mode?: string
  decisions?: number
}

export interface RSILedgerEntry {
  timestamp?: string
  kind: string
  payload?: Record<string, unknown>
}

export interface RSIStatusResponse {
  workdir: string
  intent_path: string
  configured: boolean
  readonly: boolean
  intent: RSIIntentDTO
  active_version?: RSIActiveVersion | null
  loop: RSILoopState
  ledger: RSILedgerEntry[]
  presets: RSIPresetInfo[]
}

const AUTONOMY_MODES = [
  { value: 'observe', label: 'Observe (diagnose only)' },
  { value: 'propose', label: 'Propose (generate candidates only)' },
  { value: 'shadow', label: 'Shadow (replay gate, no live traffic)' },
  { value: 'canary', label: 'Canary (scoped live validation)' },
  { value: 'auto', label: 'Auto (full closed-loop promotion)' },
]

const DECISION_BACKENDS = [
  { value: 'auto', label: 'Auto (local d3 -> hosted d3)' },
  { value: 'hosted_d3', label: 'Hosted d3 (vllm-sr/d3-flash)' },
  { value: 'local_d3', label: 'Local d3 server' },
  { value: 'router_llm', label: 'Router internal LLM (vllm-sr/rsi-internal)' },
  { value: 'openai_chat', label: 'OpenAI-compatible chat LLM' },
  { value: 'none', label: 'None (STAGE-BO continuous tuning only)' },
]

function parseOptionalNumber(raw: string): number | undefined {
  const trimmed = raw.trim()
  if (!trimmed) return undefined
  const num = Number(trimmed)
  return Number.isFinite(num) ? num : undefined
}

export function summarizeLedgerPayload(payload?: Record<string, unknown>): string {
  if (!payload) return '-'
  const parts: string[] = []
  if (typeof payload.status === 'string') parts.push(`status=${payload.status}`)
  if (typeof payload.version === 'string') parts.push(`version=${payload.version}`)
  const metrics = (payload.metrics as Record<string, unknown> | undefined) ?? payload
  if (typeof metrics.quality === 'number') {
    parts.push(`quality=${(metrics.quality * 100).toFixed(1)}%`)
  }
  if (typeof metrics.cost === 'number') {
    parts.push(`cost=$${(metrics.cost * 1000).toFixed(3)}/1k`)
  }
  if (typeof metrics.p95_ms === 'number' && metrics.p95_ms > 0) {
    parts.push(`p95=${metrics.p95_ms.toFixed(0)}ms`)
  }
  if (typeof payload.detail === 'string' && payload.detail) {
    parts.push(payload.detail.slice(0, 120))
  }
  if (parts.length > 0) return parts.join(' | ')
  const raw = JSON.stringify(payload)
  return raw.length > 140 ? `${raw.slice(0, 140)}...` : raw
}

async function readAPIError(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { error?: string; message?: string }
    if (data.error) return data.error
    if (data.message) return data.message
  } catch {
    // fall back to text
  }
  return `HTTP ${res.status}`
}

const SelfEvolutionPage: React.FC = () => {
  const user = useAuthUser()
  const { isReadonly } = useReadonly()
  const [status, setStatus] = useState<RSIStatusResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [busyAction, setBusyAction] = useState<string | null>(null)

  // Editable form state synced from status.intent
  const [name, setName] = useState('default')
  const [preset, setPreset] = useState('balanced')
  const [autonomyMode, setAutonomyMode] = useState('shadow')
  const [minQuality, setMinQuality] = useState('')
  const [maxCostPer1K, setMaxCostPer1K] = useState('')
  const [maxP95Ms, setMaxP95Ms] = useState('')
  const [maxErrorRate, setMaxErrorRate] = useState('')
  const [decisionBackend, setDecisionBackend] = useState('auto')
  const [decisionModel, setDecisionModel] = useState('')
  const [decisionURL, setDecisionURL] = useState('')
  const [exploreRate, setExploreRate] = useState('0.3')
  const [liveCanary, setLiveCanary] = useState(true)
  const [loopEvery, setLoopEvery] = useState('300')

  const hydrateForm = useCallback((next: RSIStatusResponse) => {
    const it = next.intent
    setName(it.name || 'default')
    setPreset(it.preset || 'balanced')
    setAutonomyMode(it.autonomy_mode || 'shadow')
    setMinQuality(it.min_quality != null ? String(it.min_quality) : '')
    setMaxCostPer1K(it.max_cost_per_1k != null ? String(it.max_cost_per_1k) : '')
    setMaxP95Ms(it.max_p95_ms != null ? String(it.max_p95_ms) : '')
    setMaxErrorRate(it.max_error_rate != null ? String(it.max_error_rate) : '')
    setDecisionBackend(it.decision_backend || 'auto')
    setDecisionModel(it.decision_model || '')
    setDecisionURL(it.decision_url || '')
    setExploreRate(String(it.explore_rate ?? 0.3))
    setLiveCanary(Boolean(it.live_canary))
    if (next.loop.every_seconds) {
      setLoopEvery(String(next.loop.every_seconds))
    }
  }, [])

  const fetchStatus = useCallback(
    async (syncForm: boolean) => {
      try {
        const res = await fetch(withBasePath('/api/rsi/status'))
        if (!res.ok) {
          throw new Error(await readAPIError(res))
        }
        const data = (await res.json()) as RSIStatusResponse
        setStatus(data)
        setError(null)
        if (syncForm) hydrateForm(data)
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load self-evolution status')
      } finally {
        setLoading(false)
      }
    },
    [hydrateForm],
  )

  useEffect(() => {
    void fetchStatus(true)
  }, [fetchStatus])

  const effectiveReadonly = isReadonly || Boolean(status?.readonly)
  const allowWrite = !effectiveReadonly && canWriteConfig(user)
  const allowDeploy = !effectiveReadonly && canDeployConfig(user)

  const handleSaveIntent = async () => {
    setSaving(true)
    try {
      const payload: RSIIntentDTO = {
        name: name.trim() || 'default',
        preset,
        autonomy_mode: autonomyMode,
        min_quality: parseOptionalNumber(minQuality),
        max_cost_per_1k: parseOptionalNumber(maxCostPer1K),
        max_p95_ms: parseOptionalNumber(maxP95Ms),
        max_error_rate: parseOptionalNumber(maxErrorRate),
        decision_backend: decisionBackend,
        decision_model: decisionModel.trim() || undefined,
        decision_url: decisionURL.trim() || undefined,
        explore_rate: parseOptionalNumber(exploreRate) ?? 0.3,
        live_canary: liveCanary,
        proposer: 'd3_stage_bo',
      }
      const res = await fetch(withBasePath('/api/rsi/intent'), {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      if (!res.ok) {
        throw new Error(await readAPIError(res))
      }
      const next = (await res.json()) as RSIStatusResponse
      setStatus(next)
      hydrateForm(next)
      toast.success('Self-evolution intent saved')
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save intent')
    } finally {
      setSaving(false)
    }
  }

  const handleRunOnce = async () => {
    setBusyAction('run')
    try {
      const res = await fetch(withBasePath('/api/rsi/run'), { method: 'POST' })
      if (!res.ok) {
        throw new Error(await readAPIError(res))
      }
      const data = (await res.json()) as { state?: RSIStatusResponse }
      if (data.state) setStatus(data.state)
      toast.success('Completed one self-evolution round')
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Evolution round failed')
      void fetchStatus(false)
    } finally {
      setBusyAction(null)
    }
  }

  const handleToggleLoop = async () => {
    const running = Boolean(status?.loop.running)
    setBusyAction(running ? 'stop' : 'start')
    try {
      const endpoint = running ? '/api/rsi/loop/stop' : '/api/rsi/loop/start'
      const res = await fetch(withBasePath(endpoint), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: running
          ? undefined
          : JSON.stringify({ every_seconds: parseOptionalNumber(loopEvery) ?? 300 }),
      })
      if (!res.ok) {
        throw new Error(await readAPIError(res))
      }
      await fetchStatus(false)
      toast.success(running ? 'Continuous evolution stopped' : 'Continuous evolution started')
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to update loop state')
    } finally {
      setBusyAction(null)
    }
  }

  const handleRollback = async () => {
    setBusyAction('rollback')
    try {
      const res = await fetch(withBasePath('/api/rsi/rollback'), { method: 'POST' })
      if (!res.ok) {
        throw new Error(await readAPIError(res))
      }
      const data = (await res.json()) as { state?: RSIStatusResponse }
      if (data.state) setStatus(data.state)
      toast.success('Rolled back to previous active version')
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Rollback failed')
    } finally {
      setBusyAction(null)
    }
  }

  if (loading) {
    return (
      <PageContainer>
        <div className="space-y-4">
          <Skeleton className="h-12 w-72" />
          <Skeleton className="h-64 w-full" />
        </div>
      </PageContainer>
    )
  }

  const presets = status?.presets ?? []
  const loop = status?.loop

  return (
    <PageContainer>
      <PageHeader
        title="Self-Evolution (RSI)"
        description="Continuously evolve routing recipes under quality, cost, and latency constraints using STAGE-BO and a pluggable decision model."
        icon={<Sparkles className="h-5 w-5" />}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => void fetchStatus(false)}
              disabled={busyAction !== null}
            >
              <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
              Refresh
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => void handleRunOnce()}
              disabled={!allowDeploy || !status?.configured || busyAction !== null}
            >
              <Zap className="mr-1.5 h-3.5 w-3.5" />
              {busyAction === 'run' ? 'Running...' : 'Run Once'}
            </Button>
            <Button
              variant={loop?.running ? 'destructive' : 'default'}
              size="sm"
              onClick={() => void handleToggleLoop()}
              disabled={!allowDeploy || !status?.configured || busyAction !== null}
            >
              {loop?.running ? (
                <>
                  <Square className="mr-1.5 h-3.5 w-3.5" />
                  Stop Loop
                </>
              ) : (
                <>
                  <Play className="mr-1.5 h-3.5 w-3.5" />
                  Start Loop
                </>
              )}
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => void handleRollback()}
              disabled={!allowDeploy || !status?.active_version || busyAction !== null}
            >
              <RotateCcw className="mr-1.5 h-3.5 w-3.5" />
              Rollback
            </Button>
          </div>
        }
      />

      {error && (
        <Alert tone="danger" className="mb-4">
          {error}
        </Alert>
      )}

      {effectiveReadonly && (
        <Alert className="mb-4">
          Dashboard is in read-only mode. Intent editing and evolution triggers are disabled.
        </Alert>
      )}

      <div className="mb-6 grid gap-4 md:grid-cols-3">
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Loop State</CardDescription>
            <CardTitle className="flex items-center gap-2 text-base">
              <Badge tone={loop?.running ? 'success' : 'neutral'}>
                {loop?.running ? 'Running' : 'Idle'}
              </Badge>
              {loop?.pid ? (
                <span className="text-xs font-normal text-muted-foreground">PID {loop.pid}</span>
              ) : null}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Algorithm: <code>d3_stage_bo</code>
            {loop?.every_seconds ? ` | Every ${loop.every_seconds}s` : ''}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Active Evolved Version</CardDescription>
            <CardTitle className="text-base">
              {status?.active_version?.id ?? 'Not bootstrapped'}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            {status?.active_version
              ? `Decisions: ${status.active_version.decisions ?? 0} | Mode: ${status.active_version.traffic_mode || 'full'}`
              : 'Save an intent and run once to bootstrap V0.'}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Workdir</CardDescription>
            <CardTitle className="truncate text-sm font-mono">
              {status?.workdir || '-'}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            {status?.configured ? 'Intent saved on disk' : 'No intent.yaml saved yet'}
          </CardContent>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader>
            <CardTitle>Optimization Intent</CardTitle>
            <CardDescription>
              Pick one strategy preset and optional hard caps. RSI writes versioned recipes
              automatically.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-5">
            <div>
              <Label className="mb-2 block">Strategy Preset</Label>
              <div className="grid gap-2.5 sm:grid-cols-2">
                {presets.map((p) => {
                  const selected = preset === p.id
                  return (
                    <button
                      key={p.id}
                      type="button"
                      disabled={!allowWrite}
                      onClick={() => setPreset(p.id)}
                      className={cn(
                        'rounded-lg border p-3 text-left transition-colors',
                        selected
                          ? 'border-primary bg-primary/5 ring-1 ring-primary'
                          : 'border-border hover:bg-muted/40',
                        !allowWrite && 'cursor-not-allowed opacity-60',
                      )}
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-medium">{p.label}</span>
                        {selected && <Badge tone="brand">Selected</Badge>}
                      </div>
                      <p className="mt-1 text-xs text-muted-foreground">{p.description}</p>
                    </button>
                  )
                })}
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-1.5">
                <Label htmlFor="rsi-min-quality">Min Quality (0 - 1, optional)</Label>
                <Input
                  id="rsi-min-quality"
                  type="number"
                  step="0.01"
                  min="0"
                  max="1"
                  placeholder="e.g. 0.78"
                  value={minQuality}
                  onChange={(e) => setMinQuality(e.target.value)}
                  disabled={!allowWrite}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="rsi-max-cost">Max Cost ($ / 1k req, optional)</Label>
                <Input
                  id="rsi-max-cost"
                  type="number"
                  step="0.1"
                  min="0"
                  placeholder="e.g. 4.0"
                  value={maxCostPer1K}
                  onChange={(e) => setMaxCostPer1K(e.target.value)}
                  disabled={!allowWrite}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="rsi-max-p95">Max P95 Latency (ms, optional)</Label>
                <Input
                  id="rsi-max-p95"
                  type="number"
                  step="50"
                  min="0"
                  placeholder="e.g. 1500"
                  value={maxP95Ms}
                  onChange={(e) => setMaxP95Ms(e.target.value)}
                  disabled={!allowWrite}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="rsi-max-err">Max Error Rate (0 - 1, optional)</Label>
                <Input
                  id="rsi-max-err"
                  type="number"
                  step="0.005"
                  min="0"
                  max="1"
                  placeholder="e.g. 0.02"
                  value={maxErrorRate}
                  onChange={(e) => setMaxErrorRate(e.target.value)}
                  disabled={!allowWrite}
                />
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-1.5">
                <Label>Autonomy Mode</Label>
                <Select value={autonomyMode} onValueChange={setAutonomyMode} disabled={!allowWrite}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {AUTONOMY_MODES.map((m) => (
                      <SelectItem key={m.value} value={m.value}>
                        {m.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label>Decision Model Backend</Label>
                <Select
                  value={decisionBackend}
                  onValueChange={setDecisionBackend}
                  disabled={!allowWrite}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {DECISION_BACKENDS.map((b) => (
                      <SelectItem key={b.value} value={b.value}>
                        {b.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="rsi-decision-model">Decision Model Name (optional)</Label>
                <Input
                  id="rsi-decision-model"
                  placeholder="e.g. vllm-sr/d3-flash or qwen-2.5-72b"
                  value={decisionModel}
                  onChange={(e) => setDecisionModel(e.target.value)}
                  disabled={!allowWrite}
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="rsi-decision-url">Decision Endpoint URL (optional)</Label>
                <Input
                  id="rsi-decision-url"
                  placeholder="e.g. http://127.0.0.1:8000/v1"
                  value={decisionURL}
                  onChange={(e) => setDecisionURL(e.target.value)}
                  disabled={!allowWrite}
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="rsi-explore">Shadow Explore Rate (0 - 1)</Label>
                <Input
                  id="rsi-explore"
                  type="number"
                  step="0.05"
                  min="0"
                  max="1"
                  value={exploreRate}
                  onChange={(e) => setExploreRate(e.target.value)}
                  disabled={!allowWrite}
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="rsi-loop-every">Loop Cadence (seconds)</Label>
                <Input
                  id="rsi-loop-every"
                  type="number"
                  min="10"
                  step="30"
                  value={loopEvery}
                  onChange={(e) => setLoopEvery(e.target.value)}
                  disabled={!allowWrite}
                />
              </div>
            </div>

            <div className="flex items-center justify-between rounded-md border px-3 py-2.5">
              <div>
                <div className="text-sm font-medium">Scoped Live Canary Gate</div>
                <div className="text-xs text-muted-foreground">
                  Validate promoted candidates on a scoped live traffic slice before full rollout.
                </div>
              </div>
              <Switch checked={liveCanary} onCheckedChange={setLiveCanary} disabled={!allowWrite} />
            </div>

            <div className="flex justify-end">
              <Button onClick={() => void handleSaveIntent()} disabled={!allowWrite || saving}>
                <Save className="mr-1.5 h-4 w-4" />
                {saving ? 'Saving...' : 'Save Intent'}
              </Button>
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader>
            <CardTitle>Evolution Ledger</CardTitle>
            <CardDescription>
              Recent proposals, statistical gate verdicts, and version promotions.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {loop?.last_error && (
              <Alert tone="danger" className="text-xs">
                {loop.last_error}
              </Alert>
            )}

            {status && status.ledger.length > 0 ? (
              <div className="max-h-[420px] overflow-auto rounded-md border">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Event</TableHead>
                      <TableHead>Summary</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {status.ledger.map((row, idx) => (
                      <TableRow key={`${row.timestamp ?? idx}-${row.kind}-${idx}`}>
                        <TableCell className="whitespace-nowrap align-top">
                          <Badge tone="outline">{row.kind || 'event'}</Badge>
                          {row.timestamp && (
                            <div className="mt-1 text-[11px] text-muted-foreground">
                              {row.timestamp}
                            </div>
                          )}
                        </TableCell>
                        <TableCell className="break-all text-xs text-muted-foreground">
                          {summarizeLedgerPayload(row.payload)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            ) : (
              <EmptyState
                icon={Sparkles}
                title="No evolution events yet"
                description="Save an optimization intent and click Run Once or Start Loop to begin evolving recipes."
              />
            )}

            {loop?.last_output && (
              <div>
                <Label className="mb-1 block text-xs">Latest CLI Output</Label>
                <pre className="max-h-40 overflow-auto rounded-md bg-muted p-2.5 text-[11px] leading-relaxed">
                  {loop.last_output}
                </pre>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </PageContainer>
  )
}

export default SelfEvolutionPage
