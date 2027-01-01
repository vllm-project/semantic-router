import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

describe('Config Builder entry mode', () => {
  it('opens the visual workspace instead of the DSL editor', () => {
    const source = readFileSync(new URL('./BuilderPage.tsx', import.meta.url), 'utf8')

    expect(source).toMatch(/setMode\((['"])visual\1\)/)
    expect(source).not.toMatch(/setMode\((['"])dsl\1\);\s*\n\s*}, \[setMode\]\)/)
  })

  it('gates deploy on server policy, runtime storage, and deploy permission', () => {
    const source = readFileSync(new URL('./BuilderPage.tsx', import.meta.url), 'utf8')

    expect(source).toContain('serverReadonly ||')
    expect(source).toContain('!runtimeConfigWritable ||')
    expect(source).toContain('!hasDeployPermission')
    expect(source).toContain('writable runtime configuration mount')
  })

  it('keeps a newer Router config read-only and names the fields it does not know', () => {
    const source = readFileSync(new URL('./BuilderPage.tsx', import.meta.url), 'utf8')

    expect(source).toContain('settingReadonly || unknownFields.length > 0')
    expect(source).toContain('Fields this Dashboard does not know')
  })

  it('compiles the YAML view once the configuration has loaded', () => {
    const source = readFileSync(new URL('./BuilderPage.tsx', import.meta.url), 'utf8')

    expect(source).toContain('}, [view, compilerReady, hasDslSource])')
  })

  it('refuses Format, its shortcut included, in the read-only viewer', () => {
    const source = readFileSync(new URL('./BuilderPage.tsx', import.meta.url), 'utf8')

    expect(source).toMatch(
      /const runFormat = async \(\) => \{[\s\S]{0,200}if \(serverReadonly\) return/,
    )
  })
})
