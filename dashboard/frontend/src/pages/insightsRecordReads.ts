import {
  insightsUnavailableReason,
  InsightsRequestError,
  type InsightsUnavailableReason,
} from './insightsPageApi'
import type { InsightsRecord, InsightsTrajectory } from './insightsPageTypes'
import type { fetchInsightsSessionReviews } from './insightsPageApi'

type SessionReviews = Awaited<ReturnType<typeof fetchInsightsSessionReviews>>

export interface RecordRead {
  recordId: string
  number: number
}

export interface RecordReadState {
  recordId: string
  read: number
  record: InsightsRecord | null
  trajectory: InsightsTrajectory | null
  sessionReviews: SessionReviews | undefined
  traceError: string | null
  error: string | null
  unavailable?: InsightsUnavailableReason
  notFound: boolean
  loading: boolean
}

export type RecordReadOutcome = { record: InsightsRecord } | { error: unknown }

export function initialRecordReads(recordId: string): RecordReadState {
  return {
    recordId,
    read: 0,
    record: null,
    trajectory: null,
    sessionReviews: undefined,
    traceError: null,
    error: null,
    notFound: false,
    loading: true,
  }
}

export function beginRecordRead(previous: RecordReadState, read: RecordRead): RecordReadState {
  const state = previous.recordId === read.recordId ? previous : initialRecordReads(read.recordId)
  return {
    ...state,
    read: read.number,
    loading: true,
    error: null,
    unavailable: undefined,
    notFound: false,
  }
}

export function settleRecordRead(
  state: RecordReadState,
  read: RecordRead,
  outcome: RecordReadOutcome,
): RecordReadState {
  if (state.recordId !== read.recordId || state.read !== read.number) return state
  if ('record' in outcome) {
    return {
      ...state,
      record: outcome.record,
      trajectory: null,
      sessionReviews: undefined,
      traceError: null,
      error: null,
      unavailable: undefined,
      notFound: false,
    }
  }

  const error = outcome.error
  const missing = error instanceof InsightsRequestError && error.status === 404
  const forbidden =
    error instanceof InsightsRequestError && (error.status === 401 || error.status === 403)
  const reason = insightsUnavailableReason(error)
  if (state.record && !missing && !forbidden) {
    return {
      ...state,
      error: error instanceof Error ? error.message : 'Unknown error',
      unavailable: undefined,
      notFound: false,
      loading: false,
    }
  }
  return {
    ...state,
    record: null,
    trajectory: null,
    sessionReviews: undefined,
    traceError: null,
    error: missing || reason ? null : error instanceof Error ? error.message : 'Unknown error',
    unavailable: missing ? undefined : reason,
    notFound: missing,
    loading: false,
  }
}

export function settleRecordTrajectory(
  state: RecordReadState,
  read: RecordRead,
  outcome: { trajectory: InsightsTrajectory } | { error: unknown },
): RecordReadState {
  if (state.recordId !== read.recordId || state.read !== read.number) return state
  if ('trajectory' in outcome) {
    return { ...state, trajectory: outcome.trajectory, traceError: null }
  }
  return {
    ...state,
    trajectory: null,
    traceError: outcome.error instanceof Error ? outcome.error.message : 'Unknown error',
  }
}

export function settleRecordReviews(
  state: RecordReadState,
  read: RecordRead,
  reviews: SessionReviews | undefined,
): RecordReadState {
  if (state.recordId !== read.recordId || state.read !== read.number) return state
  return { ...state, sessionReviews: reviews }
}

export function finishRecordRead(state: RecordReadState, read: RecordRead): RecordReadState {
  if (state.recordId !== read.recordId || state.read !== read.number) return state
  return { ...state, loading: false }
}
