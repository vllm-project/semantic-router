import { readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'

import ChatTaskQueue from './ChatTaskQueue'
import type { PlaygroundTask } from './ChatComponentTypes'
import { keyboardReorderTargetId } from './chatTaskQueueSupport'

const task = (id: string): PlaygroundTask => ({
  id,
  conversationId: 'conversation',
  prompt: `prompt ${id}`,
  createdAt: 1,
  requestOptions: {
    enableWebSearch: false,
    model: 'auto',
  },
})

const tasks = [task('first'), task('middle'), task('last')]

describe('Playground queue keyboard reordering', () => {
  it('finds the adjacent task for each arrow and respects the boundaries', () => {
    expect(keyboardReorderTargetId(tasks, 'middle', 'ArrowUp')).toBe('first')
    expect(keyboardReorderTargetId(tasks, 'middle', 'ArrowDown')).toBe('last')
    expect(keyboardReorderTargetId(tasks, 'first', 'ArrowUp')).toBeNull()
    expect(keyboardReorderTargetId(tasks, 'last', 'ArrowDown')).toBeNull()
    expect(keyboardReorderTargetId(tasks, 'middle', 'Enter')).toBeNull()
    expect(keyboardReorderTargetId(tasks, 'missing', 'ArrowUp')).toBeNull()
  })

  it('renders list positions and keyboard instructions on every reorder handle', () => {
    const markup = renderToStaticMarkup(
      createElement(ChatTaskQueue, {
        queuedTasks: tasks,
        onEditTask: vi.fn(),
        onDeleteTask: vi.fn(),
        onReorderTasks: vi.fn(),
      }),
    )

    expect(markup).toContain('role="list"')
    expect(markup.match(/role="listitem"/g)).toHaveLength(3)
    expect(markup).toContain('aria-posinset="2"')
    expect(markup).toContain('aria-setsize="3"')
    expect(markup).toContain('aria-keyshortcuts="ArrowUp ArrowDown"')
    expect(markup).toContain('Use Arrow Up or Arrow Down to move this queued prompt.')
  })

  it('wires keyboard moves and restores focus after the queue updates', () => {
    const source = readFileSync(new URL('./ChatTaskQueue.tsx', import.meta.url), 'utf8')

    expect(source).toContain(
      'const targetTaskId = keyboardReorderTargetId(queuedTasks, task.id, event.key)',
    )
    expect(source).toContain('focusAfterReorderRef.current = task.id')
    expect(source).toContain('onReorderTasks(task.id, targetTaskId)')
    expect(source).toContain('reorderButtonsRef.current.get(taskId)')
    expect(source).toContain('onKeyDown={(event) => handleReorderKeyDown(event, task)}')
  })
})
