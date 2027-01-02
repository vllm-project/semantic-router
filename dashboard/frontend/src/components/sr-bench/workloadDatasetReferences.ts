import type { ReviewedUpload } from './WorkloadUpload'

export function referencesAfterUploadChange(
  previous: ReviewedUpload | undefined,
  next: ReviewedUpload | undefined,
  references: Map<string, string>,
): Map<string, string> {
  if (previous?.preview.preview_sha256 === next?.preview.preview_sha256) return references
  const updated = new Map(references)
  for (const id of previous?.selected ?? []) updated.delete(id)
  for (const id of next?.selected ?? []) updated.delete(id)
  return updated
}
