import type { ReactNode } from 'react'
import { Save } from 'lucide-react'

import { Button, DetailSheetFooter, Tooltip } from '../ui'

// The footer the Decision, Signal and Projection sheets share. Each sheet
// keeps its own draft, validation and save; this only presents them.
export default function ConfigPageEditorFooter({
  readOnly,
  dirty,
  saving,
  creating,
  createLabel,
  onClose,
  onDiscard,
  onSave,
  saveTooltip,
}: {
  readOnly: boolean
  dirty: boolean
  saving: boolean
  creating: boolean
  createLabel: string
  onClose: () => void
  onDiscard: () => void
  onSave: () => void
  saveTooltip?: ReactNode
}) {
  const saveButton = (
    <Button size="sm" onClick={onSave} loading={saving} disabled={!dirty && !creating}>
      {saving ? null : <Save />}
      {creating ? createLabel : 'Save and apply'}
    </Button>
  )
  return (
    <DetailSheetFooter highlight={dirty}>
      <span className="min-w-0 truncate text-xs text-muted-foreground">
        {readOnly
          ? 'View only'
          : dirty
            ? 'Unsaved changes'
            : 'The Router validates every change when you save.'}
      </span>
      <div className="ml-auto flex items-center gap-2">
        {readOnly ? (
          <Button variant="ghost" size="sm" onClick={onClose}>
            Close
          </Button>
        ) : (
          <>
            <Button variant="ghost" size="sm" onClick={dirty ? onDiscard : onClose}>
              {dirty ? 'Discard' : 'Close'}
            </Button>
            {saveTooltip === undefined ? (
              saveButton
            ) : (
              // A disabled button gets no pointer events, so the span carries the tooltip.
              <Tooltip content={saveTooltip}>
                <span>{saveButton}</span>
              </Tooltip>
            )}
          </>
        )}
      </div>
    </DetailSheetFooter>
  )
}
