import { Lock } from 'lucide-react'

import { EmptyState } from '../ui'

/** What a page shows to an account that may not use it. */
export default function NoAccessState() {
  return (
    <div className="grid min-h-[60vh] place-items-center p-6">
      <EmptyState icon={Lock} tone="slate" title="Ask an administrator for access" />
    </div>
  )
}
