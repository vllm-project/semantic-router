import {
  Alert,
  Card,
  CardDescription,
  CardHeader,
  CardTitle,
  MiniStat,
  Skeleton,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '../ui'
import {
  formatLatency,
  formatRate,
  useDecisionObservations,
  type DecisionObservations,
} from './useDecisionObservations'

function windowLabel(observations: DecisionObservations): string {
  const records = `${observations.records.toLocaleString()} most recent requests`
  if (!observations.since) return records
  return `${records}, since ${new Date(observations.since).toLocaleString()}`
}

function AnswerBars({
  question,
  answers,
}: {
  question: string
  answers: DecisionObservations['answers']
}) {
  const total = answers.reduce((sum, answer) => sum + answer.count, 0)
  return (
    <div className="flex flex-col gap-2">
      <h4 className="font-mono text-xs text-muted-foreground">{question}</h4>
      <ul className="flex flex-col gap-1.5">
        {answers.slice(0, 8).map((answer) => {
          const share = total ? answer.count / total : 0
          return (
            <li key={answer.answer} className="flex items-center gap-3 text-xs">
              <span className="w-32 shrink-0 truncate font-mono" title={answer.answer}>
                {answer.answer}
              </span>
              <span className="h-2 flex-1 overflow-hidden rounded-full bg-muted">
                <span
                  className="block h-full rounded-full bg-chart-3"
                  style={{ width: `${Math.max(2, share * 100)}%` }}
                />
              </span>
              <span className="w-20 shrink-0 text-right tabular text-muted-foreground">
                {answer.count.toLocaleString()} · {formatRate(share)}
              </span>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

/**
 * The decision calls the Router's recent replay records show, which work
 * without Prometheus: volume, answered share, timeouts, the answers per
 * question, and latency from the Router's metrics when the Dashboard reaches
 * them.
 */
export default function DecisionCallsPanel() {
  const observation = useDecisionObservations()
  const observations = observation.data
  const latency = observations?.latency.filter((entry) => entry.p50_ms !== undefined) ?? []
  const answeredRate = observations?.requests
    ? (observations.requests - observations.failed) / observations.requests
    : null
  const answerQuestions = [...new Set(observations?.answers.map((answer) => answer.question))]

  return (
    <section className="flex flex-col gap-4" aria-labelledby="decision-calls-title">
      <div className="flex flex-col gap-0.5">
        <h2 id="decision-calls-title" className="text-[15px] font-semibold tracking-[-0.012em]">
          Decision calls
        </h2>
        <p className="text-[13px] text-muted-foreground">
          What the decision model answered for recent requests, from Router Replay.
          {observations ? ` ${windowLabel(observations)}.` : ''}
        </p>
      </div>
      {observation.error ? (
        <Alert tone="warning" title="Decision calls are unavailable">
          {observation.error}
        </Alert>
      ) : observations?.replay_unavailable ? (
        <Alert tone="warning" title="Router Replay is unavailable">
          {observations.replay_unavailable}
        </Alert>
      ) : null}
      {!observations ? (
        observation.loading ? (
          <Skeleton className="h-28 w-full rounded-xl" />
        ) : null
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <MiniStat
              label="Requests asking it"
              value={observations.requests.toLocaleString()}
              hint={`of ${observations.records.toLocaleString()} recent requests`}
            />
            <MiniStat
              label="Answered"
              value={formatRate(answeredRate)}
              hint={
                observations.failed
                  ? `${observations.failed.toLocaleString()} with a failed question`
                  : 'every question answered'
              }
            />
            <MiniStat
              label="Timeouts"
              value={observations.timed_out.toLocaleString()}
              hint="requests with a timed-out question"
            />
            <MiniStat
              label="Latency"
              value={latency.length ? `p50 ${formatLatency(latency[0].p50_ms)}` : '—'}
              hint={
                latency.length
                  ? `p95 ${formatLatency(latency[0].p95_ms)} · since the Router started`
                  : 'needs the Router metrics'
              }
            />
          </div>
          {observations.latency_unavailable ? (
            <p className="text-xs text-subtle-foreground">
              Latency: {observations.latency_unavailable}. Router Replay records do not time
              decision calls.
            </p>
          ) : null}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Answers per question</CardTitle>
                <CardDescription>The labels learned questions matched.</CardDescription>
              </CardHeader>
              <div className="flex flex-col gap-4 px-5 pb-5">
                {answerQuestions.length ? (
                  answerQuestions.map((question) => (
                    <AnswerBars
                      key={question}
                      question={question}
                      answers={observations.answers.filter(
                        (answer) => answer.question === question,
                      )}
                    />
                  ))
                ) : (
                  <p className="text-[13px] text-muted-foreground">
                    No answers in the recent records.
                  </p>
                )}
              </div>
            </Card>
            <Card>
              <CardHeader>
                <CardTitle>Calls and failures</CardTitle>
                <CardDescription>Calls by model, and the questions that failed.</CardDescription>
              </CardHeader>
              <div className="flex flex-col gap-4 px-5 pb-5">
                {observations.models.length ? (
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Model</TableHead>
                        <TableHead className="text-right">Calls</TableHead>
                        <TableHead className="text-right">Requests</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {observations.models.map((model) => (
                        <TableRow key={model.model}>
                          <TableCell className="font-mono text-xs">{model.model}</TableCell>
                          <TableCell className="text-right tabular">
                            {model.calls.toLocaleString()}
                          </TableCell>
                          <TableCell className="text-right tabular">
                            {model.requests.toLocaleString()}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                ) : (
                  <p className="text-[13px] text-muted-foreground">
                    No answered decision calls in the recent records.
                  </p>
                )}
                {observations.questions.length ? (
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Question</TableHead>
                        <TableHead className="text-right">Failures</TableHead>
                        <TableHead className="text-right">Timeouts</TableHead>
                        <TableHead>Reasons</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {observations.questions.slice(0, 12).map((question) => (
                        <TableRow key={question.question}>
                          <TableCell className="max-w-56 truncate font-mono text-xs">
                            {question.question}
                          </TableCell>
                          <TableCell className="text-right tabular">{question.errors}</TableCell>
                          <TableCell className="text-right tabular">{question.timeouts}</TableCell>
                          <TableCell className="text-xs text-muted-foreground">
                            {Object.entries(question.reasons)
                              .sort((left, right) => right[1] - left[1])
                              .map(([reason, count]) => `${reason.replace(/_/g, ' ')} ${count}`)
                              .join(', ')}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                ) : (
                  <p className="text-[13px] text-muted-foreground">
                    No question failed in the recent records.
                  </p>
                )}
              </div>
            </Card>
          </div>
        </>
      )}
    </section>
  )
}
