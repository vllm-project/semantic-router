export interface ReviewPair {
  ordinal: number
  project: string
  run: string
  messages: unknown
  answer_a: string
  answer_b: string
}

export function currentReviewPair(
  sample: ReviewPair | undefined,
  opened: boolean,
  ordinal: number | null,
  project: string,
  run: string,
): ReviewPair | undefined {
  return opened && sample?.ordinal === ordinal && sample.project === project && sample.run === run
    ? sample
    : undefined
}
