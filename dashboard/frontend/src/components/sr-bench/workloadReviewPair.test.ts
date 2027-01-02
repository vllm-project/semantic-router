import { expect, it } from 'vitest'
import { currentReviewPair, type ReviewPair } from './workloadReviewPair'

it('hides the previous pair while the next response is delayed', async () => {
  const old: ReviewPair = {
    ordinal: 7,
    project: 'project',
    run: 'run',
    messages: [],
    answer_a: 'old A',
    answer_b: 'old B',
  }
  let deliver: (sample: ReviewPair) => void = () => {}
  const pending = new Promise<ReviewPair>((resolve) => {
    deliver = resolve
  })
  expect(currentReviewPair(old, true, 7, 'project', 'run')).toBe(old)
  expect(currentReviewPair(old, true, 12, 'project', 'run')).toBeUndefined()
  deliver({ ...old, ordinal: 12, answer_a: 'new A', answer_b: 'new B' })
  const next = await pending
  expect(currentReviewPair(next, true, 12, 'project', 'run')?.answer_a).toBe('new A')
  expect(currentReviewPair(next, false, 12, 'project', 'run')).toBeUndefined()
})
