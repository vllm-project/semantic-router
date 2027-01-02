import React, { lazy, Suspense, useState, useEffect, useRef } from 'react'
import { ConfigSection } from '../components/ConfigNav'
import EditModal, { type EditFormData, FieldConfig } from '../components/EditModal'
import ViewModal, { ViewSection } from '../components/ViewModal'
import { useReadonly } from '../contexts/ReadonlyContext'
import { useAuth } from '../contexts/AuthContext'
import { canRunEvaluation, canWriteConfig } from '../utils/accessControl'
import ConfigSaveWarnings from '../components/ConfigSaveWarnings'
import { TriangleAlert } from 'lucide-react'
import RouteLoadingFallback from '../app/RouteLoadingFallback'
import { Button, EmptyState, PageContainer, toast } from '../ui'
import { responseConfigWarnings, type RouterConfigWarning } from '../utils/configSaveWarnings'
import {
  canonicalizeConfigForManagerSave,
  projectCanonicalConfigForManager,
} from './configPageCanonicalization'
import { ConfigData, getDefaultModelName, getReasoningFamiliesMap } from './configPageSupport'
import { getNormalizedModels } from './configPageModelNormalization'
import { responseErrorMessage } from './configPageRequestErrors'
import type { OpenViewModal, SaveConfigForSnapshot } from './configPageRouterSectionSupport'
import { withRequestTimeout } from '../utils/boundedRequest'

/** What a configuration save reports: whether the running stack applies it, a restart does, or the Router has not said. */
interface ConfigSaveResult {
  restartRequired: boolean
  unconfirmed?: boolean
  pending?: boolean
  message?: string
}

async function responseSaveResult(response: Response): Promise<ConfigSaveResult> {
  try {
    const body = (await response.clone().json()) as { status?: unknown; message?: unknown }
    return {
      restartRequired: body?.status === 'restart_required',
      unconfirmed: body?.status === 'unconfirmed',
      pending: body?.status === 'pending',
      message: typeof body?.message === 'string' ? body.message : undefined,
    }
  } catch {
    return { restartRequired: false }
  }
}

const ConfigPageRouterConfigSection = lazy(() => import('./ConfigPageRouterConfigSection'))
const ConfigPageModelsSection = lazy(() => import('./ConfigPageModelsSection'))
const ConfigPageSignalsSection = lazy(() => import('./ConfigPageSignalsSection'))
const ConfigPageProjectionsSection = lazy(() => import('./ConfigPageProjectionsSection'))
const ConfigPageDecisionsSection = lazy(() => import('./ConfigPageDecisionsSection'))
const ConfigPageEntrypointsRecipesSection = lazy(
  () => import('./ConfigPageEntrypointsRecipesSection'),
)
const ConfigPageMCPSection = lazy(() => import('./ConfigPageMCPSection'))

interface ConfigPageProps {
  activeSection?: ConfigSection
}

// Removed maskAddress - no longer needed after removing endpoint visibility toggle

const ConfigPage: React.FC<ConfigPageProps> = ({ activeSection = 'global-config' }) => {
  const { isReadonly } = useReadonly()
  const { user } = useAuth()
  const isMCPSection = activeSection === 'mcp'
  const configReadonly = isReadonly || !canWriteConfig(user)
  const [config, setConfig] = useState<ConfigData | null>(null)
  // Strong ETag of the snapshot behind config, used as an If-Match precondition
  // on save so a stale tab cannot overwrite a newer saved configuration (issue #7839).
  const configETagRef = useRef<string | null>(null)
  const [loading, setLoading] = useState(!isMCPSection)
  const [error, setError] = useState<string | null>(null)
  const configEditorReadonly = configReadonly

  // Effective global runtime config resolved from router defaults + config.yaml overrides

  // Tools database state
  const [saveWarnings, setSaveWarnings] = useState<RouterConfigWarning[]>([])

  // Removed visibleAddresses state - no longer needed

  // Edit modal state
  const [editModalOpen, setEditModalOpen] = useState(false)
  const [editModalTitle, setEditModalTitle] = useState('')
  const [editModalData, setEditModalData] = useState<EditFormData | null>(null)
  const [editModalFields, setEditModalFields] = useState<FieldConfig[]>([])
  const [editModalMode, setEditModalMode] = useState<'edit' | 'add'>('edit')
  const [editModalCallback, setEditModalCallback] = useState<
    ((data: EditFormData) => Promise<void>) | null
  >(null)

  // View modal state
  const [viewModalOpen, setViewModalOpen] = useState(false)
  const [viewModalTitle, setViewModalTitle] = useState('')
  const [viewModalSections, setViewModalSections] = useState<ViewSection[]>([])
  const [viewModalEditCallback, setViewModalEditCallback] = useState<(() => void) | null>(null)

  // Search state
  const [decisionsSearch, setDecisionsSearch] = useState('')
  const [signalsSearch, setSignalsSearch] = useState('')
  const [modelsSearch, setModelsSearch] = useState('')

  // Expandable rows state for models
  const [expandedModels, setExpandedModels] = useState<Set<string>>(new Set())

  useEffect(() => {
    if (isMCPSection) {
      setLoading(false)
      setError(null)
      return
    }

    void fetchConfig()
  }, [isMCPSection])

  const fetchConfig = async (showLoading = true): Promise<boolean> => {
    if (showLoading) setLoading(true)
    setError(null)
    try {
      const { data, etag } = await withRequestTimeout(async (signal) => {
        const response = await fetch('/api/router/config/all', { signal })
        if (!response.ok) {
          throw new Error(await responseErrorMessage(response))
        }
        // Parse and project before publishing the ETag: a body that cannot be
        // read must leave the editor on its previous snapshot. Publishing the
        // new ETag first would let a retry send the old config with the new
        // precondition and overwrite the newer saved configuration.
        const parsed = (await response.json()) as ConfigData
        return {
          data: projectCanonicalConfigForManager(parsed),
          etag: response.headers.get('ETag'),
        }
      })
      configETagRef.current = etag
      setConfig(data)
      return true
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to fetch config'
      if (showLoading) {
        setError(message)
        setConfig(null)
      } else {
        toast.error('The configuration could not be reloaded', { description: message })
      }
      return false
    } finally {
      if (showLoading) setLoading(false)
    }
  }

  const saveConfig = async (
    updatedConfig: ConfigData,
    snapshotETag: string | null = configETagRef.current,
  ) => {
    // Prevent save in read-only mode
    if (configReadonly) {
      throw new Error('Dashboard is in read-only mode. Configuration editing is disabled.')
    }

    try {
      setSaveWarnings([])
      const canonicalConfig = canonicalizeConfigForManagerSave(updatedConfig as ConfigData)
      const headers: Record<string, string> = { 'Content-Type': 'application/json' }
      if (snapshotETag) headers['If-Match'] = snapshotETag
      const response = await fetch('/api/router/config/update', {
        method: 'POST',
        headers,
        body: JSON.stringify(canonicalConfig),
      })

      if (response.status === 409) {
        // Another view saved a newer configuration. Keep it intact and let the
        // operator reload; do not overwrite it with this stale snapshot.
        await fetchConfig(false)
        throw new Error(
          'The configuration changed since it was loaded. It was not overwritten; reload before saving again.',
        )
      }
      if (!response.ok) {
        throw new Error(await responseErrorMessage(response))
      }
      setSaveWarnings(await responseConfigWarnings(response))
      const result = await responseSaveResult(response)
      if (result.restartRequired) {
        toast.warning('Saved. A restart applies this change.', {
          description: result.message,
          duration: 15000,
        })
      } else if (result.unconfirmed) {
        toast.warning('Saved, but the Router has not confirmed it', {
          description: result.message,
          duration: 15000,
        })
      } else if (result.pending) {
        toast('Saved to the ConfigMap', {
          description:
            result.message ??
            'The Router picks it up after the kubelet sync. Poll the config hash until it is active.',
          duration: 15000,
        })
      }

      // Refresh in place: the loading state would unmount the section, and
      // with it the warnings and editor state a section keeps.
      await fetchConfig(false)
    } catch (err) {
      throw new Error(err instanceof Error ? err.message : 'Failed to save configuration')
    }
  }

  const openEditModal = <TForm extends object>(
    title: string,
    data: TForm,
    fields: FieldConfig<TForm>[],
    callback: (data: TForm, save: SaveConfigForSnapshot) => Promise<void>,
    mode: 'edit' | 'add' = 'edit',
  ) => {
    // The callback builds its body from the config snapshot of this render.
    // Keep that snapshot's ETag: after a 409 reload the editor may still hold
    // the old draft, and a retry must fail the precondition again rather than
    // write the stale body under the newly loaded ETag.
    const snapshotETag = configETagRef.current
    setEditModalTitle(title)
    setEditModalData(data as EditFormData)
    setEditModalFields(fields as FieldConfig[])
    setEditModalMode(mode)
    setEditModalCallback(
      () => async (rawData: EditFormData) =>
        callback(rawData as TForm, (next) => saveConfig(next, snapshotETag)),
    )
    setEditModalOpen(true)
  }

  const closeEditModal = () => {
    setEditModalOpen(false)
    setEditModalData(null)
    setEditModalFields([])
    setEditModalCallback(null)
  }

  const openViewModal: OpenViewModal = (title, sections, onEdit) => {
    setViewModalTitle(title)
    setViewModalSections(sections)
    setViewModalEditCallback(() => onEdit || null)
    setViewModalOpen(true)
  }

  const listInputToArray = (input: string) =>
    input
      .split(/[\n,]/)
      .map((item) => item.trim())
      .filter(Boolean)

  const removeDecisionByName = (cfg: ConfigData, targetName: string) => {
    cfg.decisions = (cfg.decisions || []).filter((d) => d.name !== targetName)
  }

  const handleCloseViewModal = () => {
    setViewModalOpen(false)
    setViewModalTitle('')
    setViewModalSections([])
    setViewModalEditCallback(null)
  }

  const models = getNormalizedModels(config)
  const defaultModel = getDefaultModelName(config)
  const reasoningFamilies = getReasoningFamiliesMap()

  // ============================================================================
  // SECTION PANEL RENDERS
  // ============================================================================

  const renderSignalsSection = () => (
    <ConfigPageSignalsSection
      config={config}
      configETag={configETagRef.current}
      isReadonly={configEditorReadonly}
      signalsSearch={signalsSearch}
      onSignalsSearchChange={setSignalsSearch}
      saveConfig={saveConfig}
      openEditModal={openEditModal}
      openViewModal={openViewModal}
    />
  )

  const renderDecisionsSection = () => (
    <ConfigPageDecisionsSection
      config={config}
      configETag={configETagRef.current}
      isReadonly={configEditorReadonly}
      decisionsSearch={decisionsSearch}
      onDecisionsSearchChange={setDecisionsSearch}
      saveConfig={saveConfig}
      openEditModal={openEditModal}
      openViewModal={openViewModal}
      removeDecisionByName={removeDecisionByName}
      models={models}
    />
  )

  const renderProjectionsSection = () => (
    <ConfigPageProjectionsSection
      config={config}
      configETag={configETagRef.current}
      isReadonly={configEditorReadonly}
      saveConfig={saveConfig}
      openEditModal={openEditModal}
      openViewModal={openViewModal}
    />
  )

  const renderModelsSection = () => (
    <ConfigPageModelsSection
      config={config}
      isReadonly={configEditorReadonly}
      canVerifyModels={canRunEvaluation(user)}
      models={models}
      defaultModel={defaultModel}
      reasoningFamilies={reasoningFamilies}
      modelsSearch={modelsSearch}
      onModelsSearchChange={setModelsSearch}
      expandedModels={expandedModels}
      onExpandedModelsChange={setExpandedModels}
      saveConfig={saveConfig}
      openEditModal={openEditModal}
      openViewModal={openViewModal}
      listInputToArray={listInputToArray}
    />
  )

  const renderEntrypointsRecipesSection = () =>
    config ? (
      <ConfigPageEntrypointsRecipesSection
        config={config}
        configETag={configETagRef.current}
        isReadonly={configEditorReadonly}
        models={models}
        saveConfig={saveConfig}
        openEditModal={openEditModal}
        openViewModal={openViewModal}
      />
    ) : null

  // Global Config section - canonical global override editor backed by effective router defaults
  const renderGlobalConfigSection = () => (
    <ConfigPageRouterConfigSection
      config={config}
      isReadonly={configEditorReadonly}
      openEditModal={openEditModal}
      refreshConfig={async () => {
        await fetchConfig(false)
      }}
      saveConfig={saveConfig}
    />
  )

  const renderActiveSection = () => {
    switch (activeSection) {
      case 'signals':
        return renderSignalsSection()
      case 'decisions':
        return renderDecisionsSection()
      case 'projections':
        return renderProjectionsSection()
      case 'models':
        return renderModelsSection()
      case 'entrypoints-recipes':
        return renderEntrypointsRecipesSection()
      case 'global-config':
        return renderGlobalConfigSection()
      case 'mcp':
        return <ConfigPageMCPSection />
      default:
        return renderGlobalConfigSection()
    }
  }

  const pageLoading = loading

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {!isMCPSection && pageLoading ? <RouteLoadingFallback /> : null}

      {!isMCPSection && error && !pageLoading ? (
        <PageContainer>
          <EmptyState
            icon={TriangleAlert}
            tone="orange"
            title="The configuration could not be loaded"
            description={error}
            actions={<Button onClick={() => void fetchConfig()}>Try again</Button>}
          />
        </PageContainer>
      ) : null}

      {isMCPSection ? (
        <Suspense fallback={<RouteLoadingFallback />}>
          <ConfigPageMCPSection />
        </Suspense>
      ) : null}

      {!isMCPSection && config && !pageLoading && !error ? (
        <>
          {saveWarnings.length > 0 ? (
            <div className="mx-auto w-full max-w-[1360px] px-5 pt-6 md:px-8">
              <ConfigSaveWarnings warnings={saveWarnings} />
            </div>
          ) : null}
          <Suspense fallback={<RouteLoadingFallback />}>{renderActiveSection()}</Suspense>
        </>
      ) : null}

      {/* Edit Modal */}
      <EditModal
        isOpen={editModalOpen}
        onClose={closeEditModal}
        onSave={editModalCallback || (async () => {})}
        title={editModalTitle}
        data={editModalData}
        fields={editModalFields}
        mode={editModalMode}
      />

      {/* View Modal */}
      <ViewModal
        isOpen={viewModalOpen}
        onClose={handleCloseViewModal}
        onEdit={configEditorReadonly ? undefined : viewModalEditCallback || undefined}
        title={viewModalTitle}
        sections={viewModalSections}
      />
    </div>
  )
}

export default ConfigPage
