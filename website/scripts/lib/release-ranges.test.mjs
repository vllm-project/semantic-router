import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  buildReleaseRangeDefinitions,
  selectNewContributorWindow,
  selectRangeReleases,
} from './release-ranges.mjs'

const published = [
  { tagName: 'v0.4.0', name: 'Release v0.4.0', publishedAt: '2026-09-27T06:59:53Z' },
  { tagName: 'v0.2.0', name: 'Release v0.2.0', publishedAt: '2026-03-10T09:09:47Z' },
  { tagName: 'v0.3.0', name: 'Release v0.3.0', publishedAt: '2026-06-05T12:08:52Z' },
  { tagName: 'v0.1.0', name: 'Release v0.1.0', publishedAt: '2026-01-05T05:59:42Z' },
]

test('orders minor releases and drops patch, prerelease, draft and duplicate tags', () => {
  const releases = selectRangeReleases([
    ...published,
    { tagName: 'v0.4.1', publishedAt: '2026-10-01T00:00:00Z' },
    { tagName: 'v0.5.0', publishedAt: '2026-11-01T00:00:00Z', prerelease: true },
    { tagName: 'v0.6.0', publishedAt: '2026-11-02T00:00:00Z', draft: true },
    { tagName: 'v0.4.0', name: 'Duplicate', publishedAt: '2026-09-28T00:00:00Z' },
    { tagName: 'nightly', publishedAt: '2026-11-03T00:00:00Z' },
  ])

  assert.deepEqual(releases.map(release => release.tagName), ['v0.1.0', 'v0.2.0', 'v0.3.0', 'v0.4.0'])
  assert.equal(releases[3].name, 'Release v0.4.0')
})

test('builds latest → Now, each adjacent pair, project start and all time', () => {
  const ranges = buildReleaseRangeDefinitions(selectRangeReleases(published), '2026-12-01')

  assert.deepEqual(ranges.map(range => [range.id, range.kind, range.label]), [
    ['v0.4-now', 'sinceRelease', 'v0.4 → Now'],
    ['v0.3-v0.4', 'betweenReleases', 'v0.3 → v0.4'],
    ['v0.2-v0.3', 'betweenReleases', 'v0.2 → v0.3'],
    ['v0.1-v0.2', 'betweenReleases', 'v0.1 → v0.2'],
    ['start-v0.1', 'projectStart', 'v0 → v0.1'],
    ['all', 'all', 'All time'],
  ])
  assert.deepEqual(
    [ranges[0].startTagName, ranges[0].endTagName, ranges[0].startDate, ranges[0].endDate],
    ['v0.4.0', null, '2026-09-27', '2026-12-01'],
  )
  assert.deepEqual(
    [ranges[1].startTagName, ranges[1].endTagName, ranges[1].startDate, ranges[1].endDate],
    ['v0.3.0', 'v0.4.0', '2026-06-05', '2026-09-27'],
  )
})

test('a new release adds its ranges and moves the new contributor window without code changes', () => {
  const releases = selectRangeReleases([
    ...published,
    { tagName: 'v0.5.0', name: 'Release v0.5.0', publishedAt: '2026-12-15T00:00:00Z' },
  ])
  const ids = buildReleaseRangeDefinitions(releases, '2026-12-20').map(range => range.id)
  const window = selectNewContributorWindow(releases)

  assert.deepEqual(ids.slice(0, 2), ['v0.5-now', 'v0.4-v0.5'])
  assert.deepEqual([window.baseRelease.tagName, window.targetRelease.tagName], ['v0.4.0', 'v0.5.0'])
})

test('orders v0.10 after v0.9', () => {
  const releases = selectRangeReleases([
    { tagName: 'v0.10.0', publishedAt: '2027-06-01T00:00:00Z' },
    { tagName: 'v0.9.0', publishedAt: '2027-03-01T00:00:00Z' },
  ])

  assert.deepEqual(
    buildReleaseRangeDefinitions(releases, '2027-07-01').map(range => range.id),
    ['v0.10-now', 'v0.9-v0.10', 'start-v0.9', 'all'],
  )
})

test('falls back to all time without releases and has no new contributor window before two releases', () => {
  assert.deepEqual(buildReleaseRangeDefinitions([], '2026-12-01').map(range => range.id), ['all'])
  assert.equal(selectNewContributorWindow(selectRangeReleases(published.slice(0, 1))), null)
})
