import { useCallback, useState } from 'react'
import { Check, Copy } from 'lucide-react'
import { copyTextWithFeedback } from '../ui'

const CopyResponseButton = ({ copied, onCopy }: { copied: boolean; onCopy: () => void }) => {
  return (
    <button
      type="button"
      className="grid size-7 place-items-center rounded-md text-subtle-foreground outline-none transition-[color,background-color,transform] duration-150 hover:bg-accent hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/40 active:scale-95"
      onClick={onCopy}
      title={copied ? 'Copied!' : 'Copy'}
      aria-label={copied ? 'Copied!' : 'Copy'}
    >
      {copied ? (
        <Check className="size-4 text-success" strokeWidth={2.4} />
      ) : (
        <Copy className="size-4" />
      )}
    </button>
  )
}

export const MessageActionBar = ({ content }: { content: string }) => {
  const [copied, setCopied] = useState(false)

  const handleCopy = useCallback(async () => {
    if (!content) return
    if (!(await copyTextWithFeedback(content))) return
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }, [content])

  return (
    <div className="flex items-center gap-1">
      <CopyResponseButton copied={copied} onCopy={handleCopy} />
    </div>
  )
}
