import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { test } from 'node:test'

const repositoryRoot = resolve(
  dirname(fileURLToPath(import.meta.url)),
  '../../..',
)

// The post describes the MoM V1 release; the built-in catalog now ships the routing recipes instead.
const MOM_V1_MODELS = [
  'vllm-sr/mom-v1-blend',
  'vllm-sr/mom-v1-lite',
  'vllm-sr/mom-v1-flash',
  'vllm-sr/mom-v1-ultra',
  'vllm-sr/mom-v1-vault',
]

test('MoM V1 blog model series lists the released models', () => {
  const blog = readFileSync(
    resolve(
      repositoryRoot,
      'website/blog/2026-07-21-vllm-sr-new-chapter-mom.md',
    ),
    'utf8',
  )

  const blogModels = [...blog.matchAll(
    /^\| `(vllm-sr\/mom-v1-[a-z-]+)` \|/gm,
  )].map(match => match[1])

  assert.deepEqual(blogModels, MOM_V1_MODELS)
  assert.doesNotMatch(blog, /\bmom-v1-(?:light|halu|secu)\b/)
  assert.match(
    blog,
    /alt="The MoM V1 family exposes blend, lite, flash, ultra, and vault as individually versioned model identities"/,
  )
})
