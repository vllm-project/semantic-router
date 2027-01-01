import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import type { LoadContext, Plugin } from '@docusaurus/types'

/**
 * The router configuration schema names its own address in `$id`, and that address is
 * on this site. Editors and validators open it, so every build serves each schema file
 * at the path its `$id` gives. The file is read from the router source, so the address
 * answers with the schema of the code the site was built from.
 */

const SCHEMA_SOURCE_DIR = '../src/semantic-router/pkg/configschema'
const SCHEMA_FILE_PATTERN = /^router-config-v[\d.]+\.schema\.json$/

export interface PublishedConfigSchema {
  /** Path below the site root, taken from the schema's `$id`. */
  path: string
  content: string
}

export function publishedConfigSchemas(sourceDir: string, siteUrl: string): PublishedConfigSchema[] {
  return readdirSync(sourceDir)
    .filter(name => SCHEMA_FILE_PATTERN.test(name))
    .sort()
    .map((name) => {
      const content = readFileSync(join(sourceDir, name), 'utf8')
      const id = new URL((JSON.parse(content) as { $id: string }).$id)
      if (id.origin !== new URL(siteUrl).origin) {
        throw new Error(`${name}: $id ${id.href} is not on ${siteUrl}, so this site cannot serve it`)
      }
      return { path: id.pathname.replace(/^\/+/, ''), content }
    })
}

export default function configSchemaPlugin(context: LoadContext): Plugin {
  return {
    name: 'config-schema',
    async postBuild({ outDir }) {
      // Every other locale builds into its own folder below the site root.
      if (context.i18n.currentLocale !== context.i18n.defaultLocale) return
      const sourceDir = resolve(context.siteDir, SCHEMA_SOURCE_DIR)
      for (const schema of publishedConfigSchemas(sourceDir, context.siteConfig.url)) {
        const target = join(outDir, schema.path)
        mkdirSync(dirname(target), { recursive: true })
        writeFileSync(target, schema.content)
      }
    },
  }
}
