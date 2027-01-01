import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { Pager } from './pager'
import { pageOf } from './pagination'

const items = Array.from({ length: 549 }, (_, index) => index)

describe('pageOf', () => {
  it('returns one page and the range it covers', () => {
    expect(pageOf(items, 2, 25)).toMatchObject({
      page: 2,
      totalPages: 22,
      total: 549,
      start: 25,
      end: 50,
    })
    expect(pageOf(items, 2, 25).items).toHaveLength(25)
  })

  it('clamps a page past the end, as when a search shrinks the list', () => {
    expect(pageOf(items.slice(0, 30), 9, 25)).toMatchObject({ page: 2, start: 25, end: 30 })
    expect(pageOf([], 3, 25)).toMatchObject({ page: 1, totalPages: 1, start: 0, end: 0 })
  })
})

describe('Pager', () => {
  it('names the visible range with grouped numbers and offers page steps', () => {
    const markup = renderToStaticMarkup(
      <Pager
        itemLabel="recipes"
        page={3}
        totalPages={26}
        total={640}
        start={48}
        end={72}
        onPageChange={() => {}}
      />,
    )
    expect(markup).toContain('aria-label="recipes pagination"')
    expect(markup).toContain('49–72 of 640 recipes')
    expect(markup).toContain('Page 3 of 26')
    expect(markup).toContain('aria-label="Next page"')
  })

  it('keeps the count but drops page steps for a single page, and renders nothing for an empty list', () => {
    const single = renderToStaticMarkup(
      <Pager
        itemLabel="models"
        page={1}
        totalPages={1}
        total={6}
        start={0}
        end={6}
        onPageChange={() => {}}
      />,
    )
    expect(single).toContain('1–6 of 6 models')
    expect(single).not.toContain('Next page')
    expect(
      renderToStaticMarkup(
        <Pager
          itemLabel="models"
          page={1}
          totalPages={1}
          total={0}
          start={0}
          end={0}
          onPageChange={() => {}}
        />,
      ),
    ).toBe('')
  })
})
