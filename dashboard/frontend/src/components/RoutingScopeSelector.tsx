import React from 'react'

import type { RoutingScope } from '../utils/routingScopes'
import RecipePicker from './RecipePicker'
import { routingScopeOption } from './routingScopeSelectorSupport'

interface RoutingScopeSelectorProps {
  label?: string
  onChange: (scopeId: string) => void
  scopes: RoutingScope[]
  value: string
  /** Recently chosen scope ids, most recent first. */
  recent?: readonly string[]
  /** Repeat the label inside the trigger; off where a visible heading already names the control. */
  showLabel?: boolean
  size?: 'sm' | 'default'
  className?: string
}

/** Recipe scope picker: search, keyboard and a virtualized list, for configs with thousands of recipes. */
export default function RoutingScopeSelector({
  label = 'Recipe',
  onChange,
  scopes,
  value,
  recent,
  showLabel = true,
  size,
  className,
}: RoutingScopeSelectorProps) {
  const options = React.useMemo(() => scopes.map(routingScopeOption), [scopes])
  if (!options.length) return null
  return (
    <RecipePicker
      label={label}
      options={options}
      value={options.some((option) => option.id === value) ? value : options[0].id}
      onChange={onChange}
      recent={recent}
      showLabel={showLabel}
      size={size}
      className={className}
    />
  )
}
