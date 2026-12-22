import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { buildLargeRouterConfig } from '../testing/largeRouterConfig'
import { withRoutingView } from './configPageCanonicalLayout'
import DashboardRouterIntelligence, {
  INTELLIGENCE_SCOPE_LIMIT,
} from './DashboardRouterIntelligence'
import type { RouterConfig } from './dashboardPageTypes'
import { buildIntelligenceRoutingScopes } from './dashboardRouterIntelligenceSupport'

describe('DashboardRouterIntelligence', () => {
  it('lists the first recipes and links to the rest, so a fleet-sized config never grows Home', () => {
    const config = withRoutingView(buildLargeRouterConfig()) as unknown as RouterConfig
    const started = performance.now()
    const markup = renderToStaticMarkup(
      <DashboardRouterIntelligence
        config={config}
        loading={false}
        onConfigure={() => {}}
        onViewAll={() => {}}
      />,
    )
    expect(performance.now() - started).toBeLessThan(500)
    const total = buildIntelligenceRoutingScopes(config).length
    expect(total).toBeGreaterThan(600)
    expect(markup.match(/<details/g)).toHaveLength(INTELLIGENCE_SCOPE_LIMIT)
    expect(markup).toContain(`First ${INTELLIGENCE_SCOPE_LIMIT} of ${total} recipes`)
    expect(markup).toContain(`View all ${total} recipes`)
  })

  it('lists a small config in full, without a View all link', () => {
    const config = withRoutingView(
      buildLargeRouterConfig({ recipes: 3 }),
    ) as unknown as RouterConfig
    const markup = renderToStaticMarkup(
      <DashboardRouterIntelligence
        config={config}
        loading={false}
        onConfigure={() => {}}
        onViewAll={() => {}}
      />,
    )
    expect(markup.match(/<details/g)).toHaveLength(buildIntelligenceRoutingScopes(config).length)
    expect(markup).not.toContain('View all')
  })
})
