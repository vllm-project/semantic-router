import type { FieldConfig } from '../components/EditModal'
import type { ViewSection } from '../components/ViewModal'
import type { ConfigData } from './configPageSupport'

/**
 * Saves a config built from the snapshot the modal opened with. The save carries
 * that snapshot's ETag, so a retry after a 409 reload cannot overwrite the newer
 * saved config with the stale body.
 */
export type SaveConfigForSnapshot = (config: ConfigData) => Promise<void>

export type OpenEditModal = <TForm extends object>(
  title: string,
  data: TForm,
  fields: FieldConfig<TForm>[],
  callback: (data: TForm, save: SaveConfigForSnapshot) => Promise<void>,
  mode?: 'edit' | 'add',
) => void

export type OpenViewModal = (title: string, sections: ViewSection[], onEdit?: () => void) => void
