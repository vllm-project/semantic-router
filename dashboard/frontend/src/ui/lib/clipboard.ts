import { toast } from '../components/toaster'

export const CLIPBOARD_ERROR_MESSAGE = 'Could not copy to clipboard.'

export class ClipboardCopyError extends Error {
  constructor() {
    super(CLIPBOARD_ERROR_MESSAGE)
    this.name = 'ClipboardCopyError'
  }
}

function fallbackCopy(text: string): void {
  if (typeof document === 'undefined' || typeof document.execCommand !== 'function') {
    throw new ClipboardCopyError()
  }

  const textArea = document.createElement('textarea')
  textArea.value = text
  textArea.setAttribute('readonly', '')
  textArea.style.position = 'fixed'
  textArea.style.opacity = '0'
  textArea.style.pointerEvents = 'none'
  document.body.appendChild(textArea)

  try {
    textArea.select()
    textArea.setSelectionRange(0, text.length)
    if (!document.execCommand('copy')) throw new ClipboardCopyError()
  } finally {
    textArea.remove()
  }
}

export async function copyTextToClipboard(text: string): Promise<void> {
  if (
    typeof navigator !== 'undefined' &&
    navigator.clipboard &&
    typeof navigator.clipboard.writeText === 'function'
  ) {
    try {
      await navigator.clipboard.writeText(text)
      return
    } catch {
      // A user-gesture fallback may still work when the async Clipboard API is denied.
    }
  }

  try {
    fallbackCopy(text)
  } catch {
    throw new ClipboardCopyError()
  }
}

export async function copyTextWithFeedback(
  text: string,
  successMessage?: string,
  description?: string,
): Promise<boolean> {
  try {
    await copyTextToClipboard(text)
    if (successMessage) toast.success(successMessage, { description })
    return true
  } catch {
    toast.error(CLIPBOARD_ERROR_MESSAGE, {
      description: 'Allow clipboard access in this browser, then try again.',
    })
    return false
  }
}
