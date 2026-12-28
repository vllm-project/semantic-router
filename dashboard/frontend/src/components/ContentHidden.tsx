import { Lock } from 'lucide-react'

import { cn } from '../ui'

/** Stands in for request text the signed-in account may not see. */
export default function ContentHidden({
  label = 'Content hidden',
  className,
}: {
  label?: string
  className?: string
}) {
  return (
    <span
      className={cn('inline-flex items-center gap-1.5 text-xs text-muted-foreground', className)}
    >
      <Lock className="size-3.5 shrink-0" aria-hidden="true" />
      {label}
    </span>
  )
}
