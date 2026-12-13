import {
  createContext,
  createElement,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react'

import { buildModelProviders, type ConfigDocument } from '../../pages/insightsConfigFacts'
import { fetchAbortableInsightsJSON } from '../../pages/insightsPageRequestSupport'
import { isOnPrem } from './brandMarks'

const ModelProvidersContext = createContext<Record<string, string>>({})

export function useOnPrem(model: string): boolean {
  return isOnPrem(model, useContext(ModelProvidersContext))
}

export function useModelProviders(): Record<string, string> {
  return useContext(ModelProvidersContext)
}

/**
 * The provider the Router configuration serves each model from, read once for
 * the page; `sample` stands in for it on sample data. A viewer who may not read
 * the configuration gets none, and no model shows as on-prem.
 */
export function ModelProvidersProvider({
  sample,
  children,
}: {
  sample: Record<string, string> | null
  children: ReactNode
}) {
  const [providers, setProviders] = useState<Record<string, string>>(sample ?? {})
  useEffect(() => {
    if (sample) {
      setProviders(sample)
      return
    }
    const abort = new AbortController()
    fetchAbortableInsightsJSON<ConfigDocument>(
      '/api/router/config/all',
      'router config',
      abort.signal,
    )
      .then((config) => setProviders(buildModelProviders(config)))
      .catch(() => undefined)
    return () => abort.abort()
  }, [sample])
  return createElement(ModelProvidersContext.Provider, { value: providers }, children)
}
