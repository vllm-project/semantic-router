import assert from 'node:assert/strict'
import test from 'node:test'

import linkPreviews, { config } from '../../netlify/edge-functions/link-previews.mjs'

const serve = (body, type, status = 200) =>
  linkPreviews(new Request('https://vllm-sr.ai/blog/a-post/'), {
    next: async () => new Response(body, { status, headers: { 'content-type': type, 'x-kept': 'yes' } }),
  })

test('a page keeps its text and card image, and loses the images in its body', async () => {
  const response = await serve(
    '<head><meta property="og:image" content="https://vllm-sr.ai/img/blog/a/hero.png"></head>'
    + '<body><p>Text</p><img src="/img/logo.png"/><picture>'
    + '<source media="(max-width: 640px)" srcset="/img/blog/a/narrow.webp">'
    + '<IMG alt="A figure" src="/img/blog/a/wide.webp"></picture></body>',
    'text/html; charset=UTF-8',
  )
  assert.equal(
    await response.text(),
    '<head><meta property="og:image" content="https://vllm-sr.ai/img/blog/a/hero.png"></head>'
    + '<body><p>Text</p><picture></picture></body>',
  )
  assert.equal(response.status, 200)
  assert.equal(response.headers.get('x-kept'), 'yes')
})

test('a missing page keeps its status', async () => {
  const response = await serve('<p>Not found</p>', 'text/html', 404)
  assert.equal(response.status, 404)
})

test('an image passes through untouched', async () => {
  const bytes = new Uint8Array([0x3C, 0x69, 0x6D, 0x67, 0x3E, 0xFF])
  const response = await serve(bytes, 'image/png')
  assert.deepEqual(new Uint8Array(await response.arrayBuffer()), bytes)
})

test('it runs for HatchFeed alone', () => {
  const runs = agent => new RegExp(config.header['user-agent']).test(agent)
  assert.ok(runs('HatchFeed/1.0 (+https://agent.meta.ai; link preview)'))
  for (const agent of [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36',
    'facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)',
    'meta-webindexer/1.1 (+https://developers.facebook.com/docs/sharing/webmasters/crawler)',
    'Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)',
  ]) {
    assert.ok(!runs(agent), agent)
  }
})
