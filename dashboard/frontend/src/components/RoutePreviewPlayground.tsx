import { useState } from 'react'
import { CornerDownLeft, Play } from 'lucide-react'

import {
  Alert,
  Badge,
  Button,
  Card,
  Kbd,
  Label,
  PageContainer,
  PageHeader,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  Textarea,
} from '../ui'
import { runTestQueryPreview } from '../pages/topology/hooks/useTestQuery'
import type { TestQueryResult } from '../pages/topology/types'
import { formatInsightsDecisionName } from '../pages/insightsPageSupport'
import { formatLatency } from '../pages/insightsDisplayFormat'
import { usePlaygroundRoutingModel } from './usePlaygroundRoutingModel'

const CHAT_ENDPOINT = '/api/router/v1/chat/completions'

/**
 * The Playground for an account that may preview routes but not make a model
 * answer: it shows the signals, decision and model a prompt would get.
 */
export default function RoutePreviewPlayground() {
  const routing = usePlaygroundRoutingModel(CHAT_ENDPOINT)
  const [prompt, setPrompt] = useState('')
  const [running, setRunning] = useState(false)
  const [result, setResult] = useState<TestQueryResult | null>(null)
  const recipe = routing.models.find((option) => option.id === routing.model)?.recipe

  const run = async () => {
    if (!prompt.trim() || running) return
    setRunning(true)
    try {
      setResult(await runTestQueryPreview(prompt.trim(), routing.model || undefined, { recipe }))
    } finally {
      setRunning(false)
    }
  }

  const model = result?.selectedModel ?? result?.matchedModels[0]
  return (
    <PageContainer>
      <PageHeader
        title="Playground"
        description="Preview the route a prompt takes: the signals it matches, the decision and the model it would reach. Your account previews routes; no model is called."
      />
      <Card className="flex flex-col gap-4 p-4" data-testid="route-preview-playground">
        <div className="flex flex-wrap items-end gap-3">
          <div className="flex min-w-56 flex-col gap-2">
            <Label htmlFor="route-preview-model">Model</Label>
            <Select
              value={routing.model}
              onValueChange={routing.setModel}
              disabled={!routing.models.length}
            >
              <SelectTrigger id="route-preview-model" className="w-64" aria-label="Model">
                <SelectValue
                  placeholder={
                    routing.status === 'error' ? 'No model advertised' : 'Loading models…'
                  }
                />
              </SelectTrigger>
              <SelectContent>
                {routing.models.map((option) => (
                  <SelectItem key={option.id} value={option.id}>
                    {option.id}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>
        <div className="flex flex-col gap-2">
          <Label htmlFor="route-preview-prompt">Prompt</Label>
          <Textarea
            id="route-preview-prompt"
            rows={4}
            value={prompt}
            placeholder="Type a prompt a user might send…"
            onChange={(event) => setPrompt(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
                event.preventDefault()
                void run()
              }
            }}
          />
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-subtle-foreground">
            A dry-run route preview; no model is called.
          </span>
          <span className="ml-auto flex items-center gap-1 text-[11px] text-subtle-foreground">
            <Kbd>⌘</Kbd>
            <Kbd>
              <CornerDownLeft className="size-3" />
            </Kbd>
          </span>
          <Button size="sm" onClick={() => void run()} loading={running} disabled={!prompt.trim()}>
            {running ? null : <Play />}
            Preview the route
          </Button>
        </div>
      </Card>
      {result ? (
        result.isAccurate ? (
          <Card
            className="mt-4 overflow-hidden"
            data-testid="route-preview-result"
            aria-live="polite"
          >
            <div className="grid grid-cols-1 divide-y divide-border sm:grid-cols-3 sm:divide-x sm:divide-y-0">
              <Cell
                label="Decision"
                value={
                  result.matchedDecision
                    ? formatInsightsDecisionName(result.matchedDecision)
                    : 'No decision matched'
                }
              />
              <Cell label="Model" value={model ?? 'Not selected'} />
              <Cell label="Routing time" value={formatLatency(result.routingLatency ?? 0)} />
            </div>
            <div className="flex flex-wrap items-center gap-1.5 border-t border-border px-4 py-3">
              <span className="mr-1 text-xs text-subtle-foreground">Signals matched</span>
              {result.matchedSignals.length ? (
                result.matchedSignals.map((signal) => (
                  <Badge key={`${signal.type}:${signal.name}`} tone="outline">
                    {signal.name}
                  </Badge>
                ))
              ) : (
                <span className="text-[13px] text-muted-foreground">None</span>
              )}
            </div>
            {result.selectionReason ? (
              <p className="border-t border-border px-4 py-3 text-[13px] text-muted-foreground">
                {result.selectionReason}
              </p>
            ) : null}
          </Card>
        ) : (
          <div className="mt-4" aria-live="polite">
            <Alert tone="warning" title="No route preview">
              {result.warning ?? 'The route preview is unavailable.'}
            </Alert>
          </div>
        )
      ) : null}
    </PageContainer>
  )
}

function Cell({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex min-w-0 flex-col gap-1 px-4 py-3">
      <span className="text-xs text-subtle-foreground">{label}</span>
      <span className="min-w-0 truncate text-[13px] font-medium">{value}</span>
    </div>
  )
}
