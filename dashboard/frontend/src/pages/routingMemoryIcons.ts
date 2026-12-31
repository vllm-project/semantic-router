// The icon vocabulary of the routing-memory page. Every icon stands beside
// the label or number it marks, never instead of it.
import type { LucideIcon } from 'lucide-react'
import {
  Anchor,
  ArrowRightLeft,
  BrainCircuit,
  CircleAlert,
  CircleArrowDown,
  CircleArrowUp,
  CircleDashed,
  CircleDot,
  CircleHelp,
  CloudOff,
  Flame,
  Gauge,
  Hourglass,
  Lock,
  Minus,
  Scale,
  ShieldAlert,
  Snowflake,
  Sparkles,
  Split,
  Tag,
  Telescope,
  ThermometerSun,
  ThumbsDown,
  ThumbsUp,
  Undo2,
  Zap,
} from 'lucide-react'

import type { TurnTrace } from './routingMemoryTypes'

const ACTION_ICONS: Record<string, LucideIcon> = {
  keep: Anchor,
  effort_up: Gauge,
  model_up: CircleArrowUp,
  next_model: ArrowRightLeft,
  down: CircleArrowDown,
  fresh: Sparkles,
  return: Undo2,
}

export const actionIcon = (action: string): LucideIcon => ACTION_ICONS[action] ?? CircleDot

export interface ReasonInfo {
  label: string
  /** A hold kept the step, a guard ruled an action out, an ask narrowed the actions to the user's. */
  kind: 'hold' | 'guard' | 'ask'
  icon: LucideIcon
  detail: string
}

// The session policy's rules (sessionpolicy.choose): the reason the action
// with the highest utility was not the one chosen.
const RULES: Record<string, ReasonInfo> = {
  min_dwell: {
    label: 'Minimum dwell',
    kind: 'hold',
    icon: Hourglass,
    detail: 'Held: the session switched too recently, with no new negative evidence.',
  },
  max_switches: {
    label: 'Switch budget',
    kind: 'hold',
    icon: Lock,
    detail: 'Held: the session used its switches for the last four instructions.',
  },
  margin: {
    label: 'Within margin',
    kind: 'hold',
    icon: Scale,
    detail: 'Kept: no action beat keep by the margin.',
  },
  down_needs_a_reason: {
    label: 'Down needs a reason',
    kind: 'guard',
    icon: ShieldAlert,
    detail: 'Guard: stepping down needs a new task or an ask for faster answers.',
  },
  fresh_needs_a_new_task: {
    label: 'Fresh needs a new task',
    kind: 'guard',
    icon: ShieldAlert,
    detail: 'Guard: a fresh step needs a new task.',
  },
  explicit_faster: {
    label: 'Asked for faster',
    kind: 'ask',
    icon: Zap,
    detail: 'The user asked for faster answers: only down or fresh could be chosen.',
  },
  explicit_deeper: {
    label: 'Asked for deeper',
    kind: 'ask',
    icon: Telescope,
    detail: 'The user asked for a deeper answer: only raising effort or the model could be chosen.',
  },
  explicit_another_approach: {
    label: 'Asked for another approach',
    kind: 'ask',
    icon: Split,
    detail: 'The user asked for another approach: only the next model could be chosen.',
  },
}

export function ruleInfo(rule: string): ReasonInfo {
  return (
    RULES[rule] ?? {
      label: rule.replace(/_/g, ' '),
      kind: 'guard',
      icon: ShieldAlert,
      detail: `The policy's rule ${rule} decided.`,
    }
  )
}

export interface SourceInfo {
  label: string
  detail: string
  icon: LucideIcon
  tone: 'model' | 'fallback' | 'none'
}

/** Who answered the turn's continuity and feedback questions. */
export function sourceInfo(turn: Pick<TurnTrace, 'source' | 'fallback_cause'>): SourceInfo {
  if (turn.source === 'system_one')
    return {
      label: 'Decision model',
      detail: 'The decision model answered the continuity and feedback questions.',
      icon: BrainCircuit,
      tone: 'model',
    }
  if (turn.source === 'fallback') {
    switch (turn.fallback_cause) {
      case 'unavailable':
        return {
          label: 'Fallback · call failed',
          detail: 'The decision call failed, so the deterministic fallback decided.',
          icon: CloudOff,
          tone: 'fallback',
        }
      case 'unanswered':
        return {
          label: 'Fallback · unanswered',
          detail:
            'The decision model left a question unanswered, so the deterministic fallback decided.',
          icon: CircleHelp,
          tone: 'fallback',
        }
      case 'cue':
        return {
          label: 'Fallback · cue',
          detail: 'A conversation cue stood in for a missing answer.',
          icon: Tag,
          tone: 'fallback',
        }
      default:
        return {
          label: 'Fallback',
          detail: 'The deterministic fallback decided.',
          icon: CircleDashed,
          tone: 'fallback',
        }
    }
  }
  return {
    label: 'Not recorded',
    detail: 'The session policy recorded nothing for this turn.',
    icon: CircleDashed,
    tone: 'none',
  }
}

export const FEEDBACK_ICONS: Record<string, LucideIcon> = {
  positive: ThumbsUp,
  neutral: Minus,
  'negative-explicit': ThumbsDown,
  'negative-implicit': CircleAlert,
}

export interface Warmth {
  label: string
  icon: LucideIcon
  color: string
}

/** P(warm) at the turn in three bands, always shown with the probability itself. */
export function warmth(pWarm: number): Warmth {
  if (pWarm >= 2 / 3) return { label: 'Warm', icon: Flame, color: '#D55E00' }
  if (pWarm >= 1 / 3) return { label: 'Cooling', icon: ThermometerSun, color: '#E69F00' }
  return { label: 'Cold', icon: Snowflake, color: '#56B4E9' }
}
