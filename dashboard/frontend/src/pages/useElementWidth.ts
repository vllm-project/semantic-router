import { useEffect, useRef, useState, type RefObject } from 'react'

/** The element's content width, kept current as it resizes. */
export function useElementWidth<T extends HTMLElement>(fallback = 960): [RefObject<T>, number] {
  const ref = useRef<T>(null)
  const [width, setWidth] = useState(fallback)
  useEffect(() => {
    const element = ref.current
    if (!element) return
    const measure = () =>
      setWidth(Math.max(320, Math.round(element.getBoundingClientRect().width) || fallback))
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [fallback])
  return [ref, width]
}
