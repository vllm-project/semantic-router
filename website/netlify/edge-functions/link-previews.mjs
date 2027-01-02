// HatchFeed builds the link cards in Meta's Muse. A card needs the page's text and its og:image,
// but HatchFeed also downloads every <img> and <source> on the page, at full size, for each card:
// nearly half of vllm-sr.ai's bandwidth in the week to 30 December 2026. It never asks for
// robots.txt. So it gets the page without them. The og:image is named in <head> and stays.
export default async function linkPreviews(_request, context) {
  const response = await context.next()
  if (!response.headers.get('content-type')?.startsWith('text/html')) return response

  const html = await response.text()
  return new Response(html.replace(/<(?:img|source)\b[^>]*>/gi, ''), response)
}

export const config = {
  path: '/*',
  header: { 'user-agent': 'HatchFeed' },
}
