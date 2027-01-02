import { afterEach, describe, expect, it, vi } from 'vitest'

const notifications = vi.hoisted(() => ({
  success: vi.fn(),
  error: vi.fn(),
}))

vi.mock('../components/toaster', () => ({ toast: notifications }))

import {
  CLIPBOARD_ERROR_MESSAGE,
  ClipboardCopyError,
  copyTextToClipboard,
  copyTextWithFeedback,
} from './clipboard'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

describe('clipboard copy support', () => {
  it('uses the Clipboard API with the exact text and reports success afterward', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal('navigator', { clipboard: { writeText } })

    expect(await copyTextWithFeedback('exact text', 'Copied')).toBe(true)
    expect(writeText).toHaveBeenCalledWith('exact text')
    expect(notifications.success).toHaveBeenCalledWith('Copied', { description: undefined })
    expect(notifications.error).not.toHaveBeenCalled()
  })

  it('falls back when the Clipboard API is unavailable or rejects', async () => {
    const textarea = {
      value: '',
      style: {},
      setAttribute: vi.fn(),
      select: vi.fn(),
      setSelectionRange: vi.fn(),
      remove: vi.fn(),
    }
    const execCommand = vi.fn().mockReturnValue(true)
    vi.stubGlobal('navigator', {
      clipboard: { writeText: vi.fn().mockRejectedValue(new Error('denied')) },
    })
    vi.stubGlobal('document', {
      createElement: vi.fn().mockReturnValue(textarea),
      body: { appendChild: vi.fn() },
      execCommand,
    })

    await expect(copyTextToClipboard('fallback text')).resolves.toBeUndefined()
    expect(textarea.value).toBe('fallback text')
    expect(execCommand).toHaveBeenCalledWith('copy')
    expect(textarea.remove).toHaveBeenCalledOnce()
  })

  it('reports failure when neither clipboard path succeeds', async () => {
    const textarea = {
      value: '',
      style: {},
      setAttribute: vi.fn(),
      select: vi.fn(),
      setSelectionRange: vi.fn(),
      remove: vi.fn(),
    }
    vi.stubGlobal('navigator', {
      clipboard: { writeText: vi.fn().mockRejectedValue(new Error('denied')) },
    })
    vi.stubGlobal('document', {
      createElement: vi.fn().mockReturnValue(textarea),
      body: { appendChild: vi.fn() },
      execCommand: vi.fn().mockReturnValue(false),
    })

    await expect(copyTextToClipboard('text')).rejects.toBeInstanceOf(ClipboardCopyError)
    expect(await copyTextWithFeedback('text', 'Copied')).toBe(false)
    expect(notifications.success).not.toHaveBeenCalled()
    expect(notifications.error).toHaveBeenCalledWith(CLIPBOARD_ERROR_MESSAGE, {
      description: 'Allow clipboard access in this browser, then try again.',
    })
  })
})
