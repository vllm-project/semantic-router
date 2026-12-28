// Whether the session policy scored a turn, why it did not, and which of the
// turn's fields are readings rather than the defaults the Router fills in
// (extproc routingMemoryTurn): a turn whose first record carries no
// session-policy trace is unrecorded and has no answers; a trace without
// actions is one the policy had nothing to score (sessionpolicy
// Memory.Unscored), whose cache evidence it reads against no held step; and a
// turn's tool results are what the next turn's trace read of it.
import type { LucideIcon } from 'lucide-react'
import {
  Bot,
  CircleDashed,
  CircleHelp,
  CircleSlash2,
  Flag,
  Layers,
  LocateOff,
  PowerOff,
  Signpost,
  Wrench,
} from 'lucide-react'

import type { TurnTrace } from './routingMemoryTypes'

export const isScored = (turn: Pick<TurnTrace, 'utilities'>) =>
  Object.keys(turn.utilities).length > 0

export interface UnscoredReason {
  /** The reason code: the Router's `unscored_reason`, or what the turn's fields give. */
  code: string
  label: string
  detail: string
  icon: LucideIcon
}

const REASONS: Record<string, Omit<UnscoredReason, 'code'>> = {
  // From the turn's fields.
  unrecorded: {
    label: 'No policy trace',
    icon: CircleDashed,
    detail: "This turn's first request carries no session-policy trace.",
  },
  first_turn: {
    label: "Session's first turn",
    icon: Flag,
    detail: 'Nothing to score against yet: the session holds no step.',
  },
  no_actions: {
    label: 'No actions to score',
    icon: CircleSlash2,
    detail: 'The policy recorded answers but no actions: no step held, or no models to score.',
  },
  // As a Router that names the reason sends it.
  first_instruction: {
    label: 'First instruction',
    icon: Flag,
    detail: "The routing memory's first instruction: no step held yet.",
  },
  no_held_step: {
    label: 'No step held',
    icon: LocateOff,
    detail: 'The session held no step for the policy to score from.',
  },
  no_decision: {
    label: 'No models to score',
    icon: Signpost,
    detail: 'No decision matched, or the matched decision lists no models.',
  },
  tool_turn: {
    label: 'Held tool turn',
    icon: Wrench,
    detail: 'Led by a held tool request; the policy scores instructions only.',
  },
  subagent: {
    label: 'Sub-agent turn',
    icon: Bot,
    detail: "A sub-agent's request; the policy scores the main agent's instructions.",
  },
  side_request: {
    label: 'Side request',
    icon: Layers,
    detail: 'A side request, such as a title or a compaction, not an instruction.',
  },
  policy_off: {
    label: 'Policy off',
    icon: PowerOff,
    detail: 'Recorded while the session policy was off.',
  },
}

/**
 * Why the session policy left a turn unscored, or null for a scored turn. A
 * reason the Router names wins, and one this page does not know shows as its
 * code; without one, the turn's source and position say what they can.
 */
export function unscoredReason(
  turn: Pick<TurnTrace, 'utilities' | 'source' | 'turn' | 'unscored_reason'>,
  session: { recordedTurns?: number } = {},
): UnscoredReason | null {
  if (isScored(turn)) return null
  const named = turn.unscored_reason
  if (named) {
    return {
      code: named,
      ...(REASONS[named] ?? {
        label: named.replace(/_/g, ' '),
        icon: CircleHelp,
        detail: 'The reason the Router gives for leaving the turn unscored.',
      }),
    }
  }
  if (turn.source === 'unrecorded') {
    return {
      code: 'unrecorded',
      ...REASONS.unrecorded,
      ...(session.recordedTurns === 0
        ? { detail: "None of this session's turns carries a session-policy trace." }
        : {}),
    }
  }
  const code = turn.turn === 1 ? 'first_turn' : 'no_actions'
  return { code, ...REASONS[code] }
}

/** Which of a turn's fields the Router read rather than filled with a default. */
export interface TurnReadings {
  /** The trace's answers, complexity and pace. */
  trace: boolean
  /** The cache prefix and P(warm) of the held step, which only a scored trace has. */
  cache: boolean
  /** Tool results, failures, test, retry and interrupt, which the next turn's trace read. */
  tools: boolean
}

export function turnReadings(
  turn: Pick<TurnTrace, 'source' | 'utilities'>,
  next: Pick<TurnTrace, 'source'> | null | undefined,
): TurnReadings {
  return {
    trace: turn.source !== 'unrecorded',
    cache: turn.source !== 'unrecorded' && isScored(turn),
    tools: Boolean(next && next.source !== 'unrecorded'),
  }
}

/** A record id short enough for a chip: its first eight and last four characters. */
export const shortRecordId = (id: string) =>
  id.length > 14 ? `${id.slice(0, 8)}…${id.slice(-4)}` : id
