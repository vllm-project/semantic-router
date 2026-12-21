// The path the dashboard is served under, such as /vllm-sr behind a reverse
// proxy: the <base href> the dashboard backend writes into the page, "" at the
// root. Relative asset URLs resolve against the same base.
export function appBasePath(): string {
  if (typeof document === 'undefined' || typeof document.querySelector !== 'function' || typeof window === 'undefined') {
    return ''
  }
  const href = document.querySelector('base')?.getAttribute('href')
  if (!href) {
    return ''
  }
  return new URL(href, window.location.origin).pathname.replace(/\/+$/, '')
}

// withBasePath puts the base path in front of a root-relative path, so a link,
// an image or a request made by path stays under the dashboard. Other URLs and
// paths already under the base come back as they are.
export function withBasePath(path: string): string {
  const base = appBasePath()
  if (!base || !path.startsWith('/') || path.startsWith('//') || path === base || path.startsWith(`${base}/`)) {
    return path
  }
  return `${base}${path}`
}
