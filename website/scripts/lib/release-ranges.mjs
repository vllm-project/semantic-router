// Patch releases do not open a new leaderboard window, so only vX.Y.0 tags count.
const RANGE_RELEASE_TAG = /^v(\d+)\.(\d+)\.0$/

export function selectRangeReleases(releases) {
  const byTag = new Map()

  for (const release of releases) {
    if (!release?.tagName || !release.publishedAt || release.draft || release.prerelease) {
      continue
    }

    if (!RANGE_RELEASE_TAG.test(release.tagName) || byTag.has(release.tagName)) {
      continue
    }

    byTag.set(release.tagName, {
      tagName: release.tagName,
      name: release.name ?? release.tagName,
      publishedAt: release.publishedAt,
    })
  }

  return [...byTag.values()].sort(compareReleaseTags)
}

export function releaseShortName(tagName) {
  const match = tagName.match(RANGE_RELEASE_TAG)

  return match ? `v${match[1]}.${match[2]}` : tagName
}

export function buildReleaseRangeDefinitions(releases, generatedAt) {
  if (releases.length === 0) {
    return [allTimeRange(generatedAt)]
  }

  const ascending = [...releases].sort(compareReleaseTags)
  const latest = ascending[ascending.length - 1]
  const first = ascending[0]
  const ranges = [{
    id: `${releaseShortName(latest.tagName)}-now`,
    kind: 'sinceRelease',
    label: `${releaseShortName(latest.tagName)} → Now`,
    startRelease: releaseShortName(latest.tagName),
    endRelease: null,
    startTagName: latest.tagName,
    endTagName: null,
    startDate: dateOf(latest),
    endDate: generatedAt,
    description: `Current non-merge commit activity after ${latest.tagName}.`,
  }]

  for (let index = ascending.length - 1; index > 0; index -= 1) {
    const start = ascending[index - 1]
    const end = ascending[index]
    ranges.push({
      id: `${releaseShortName(start.tagName)}-${releaseShortName(end.tagName)}`,
      kind: 'betweenReleases',
      label: `${releaseShortName(start.tagName)} → ${releaseShortName(end.tagName)}`,
      startRelease: releaseShortName(start.tagName),
      endRelease: releaseShortName(end.tagName),
      startTagName: start.tagName,
      endTagName: end.tagName,
      startDate: dateOf(start),
      endDate: dateOf(end),
      description: `Non-merge commit activity between ${start.tagName} and ${end.tagName}.`,
    })
  }

  ranges.push({
    id: `start-${releaseShortName(first.tagName)}`,
    kind: 'projectStart',
    label: `v0 → ${releaseShortName(first.tagName)}`,
    startRelease: null,
    endRelease: releaseShortName(first.tagName),
    startTagName: null,
    endTagName: first.tagName,
    startDate: null,
    endDate: dateOf(first),
    description: `Initial non-merge commit activity through ${first.tagName}.`,
  })
  ranges.push(allTimeRange(generatedAt))

  return ranges
}

export function selectNewContributorWindow(releases) {
  if (releases.length < 2) {
    return null
  }

  const ascending = [...releases].sort(compareReleaseTags)

  return {
    baseRelease: ascending[ascending.length - 2],
    targetRelease: ascending[ascending.length - 1],
  }
}

function allTimeRange(generatedAt) {
  return {
    id: 'all',
    kind: 'all',
    label: 'All time',
    startRelease: null,
    endRelease: null,
    startTagName: null,
    endTagName: null,
    startDate: null,
    endDate: generatedAt,
    description: 'Full repository non-merge commit history.',
  }
}

function compareReleaseTags(left, right) {
  const [, leftMajor, leftMinor] = left.tagName.match(RANGE_RELEASE_TAG)
  const [, rightMajor, rightMinor] = right.tagName.match(RANGE_RELEASE_TAG)

  return Number(leftMajor) - Number(rightMajor) || Number(leftMinor) - Number(rightMinor)
}

function dateOf(release) {
  return release.publishedAt.slice(0, 10)
}
