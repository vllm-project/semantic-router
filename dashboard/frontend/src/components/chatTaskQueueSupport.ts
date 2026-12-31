import type { PlaygroundTask } from './ChatComponentTypes'

export function keyboardReorderTargetId(
  queuedTasks: readonly PlaygroundTask[],
  taskId: string,
  key: string,
): string | null {
  const direction = key === 'ArrowUp' ? -1 : key === 'ArrowDown' ? 1 : 0
  if (direction === 0) return null

  const currentIndex = queuedTasks.findIndex((task) => task.id === taskId)
  if (currentIndex < 0) return null
  return queuedTasks[currentIndex + direction]?.id ?? null
}
