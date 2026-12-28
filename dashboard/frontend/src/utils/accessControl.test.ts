import { describe, expect, it } from 'vitest'

import {
  canAccessDashboardPath,
  canAccessReplayFlowDetails,
  canDeployConfig,
  canManageMCP,
  canUseTools,
  canManageUsers,
  canPreviewRouting,
  canRunInference,
  canRunEvaluation,
  canSubmitFeedback,
  canViewUsers,
  canWriteConfig,
  canWriteEvaluation,
} from './accessControl'

describe('config write access', () => {
  it('allows explicit config writers and write-capable roles', () => {
    expect(canWriteConfig({ role: 'read', permissions: ['config.write'] })).toBe(true)
    expect(canWriteConfig({ role: 'admin' })).toBe(true)
    expect(canWriteConfig({ role: 'write' })).toBe(true)
  })

  it('keeps read-only users out of mutating dashboard controls', () => {
    expect(canWriteConfig({ role: 'read', permissions: ['config.read'] })).toBe(false)
    expect(canWriteConfig({ role: 'write', permissions: ['config.read'] })).toBe(false)
    expect(canWriteConfig({ role: 'admin', permissions: [] })).toBe(false)
    expect(canWriteConfig(null)).toBe(false)
  })

  it('treats an explicit permissions list as authoritative on every protected surface', () => {
    const explicitReader = { role: 'admin', permissions: ['config.read'] }
    const emptyAdmin = { role: 'admin', permissions: [] }

    expect(canAccessReplayFlowDetails(explicitReader)).toBe(false)
    expect(canManageMCP(explicitReader)).toBe(false)
    expect(canAccessReplayFlowDetails(emptyAdmin)).toBe(false)
    expect(canManageMCP(emptyAdmin)).toBe(false)
  })

  it('uses legacy role fallback only when permissions are absent', () => {
    expect(canAccessReplayFlowDetails({ role: 'write' })).toBe(true)
    expect(canAccessReplayFlowDetails({ role: 'read' })).toBe(false)
    expect(canManageMCP({ role: 'admin' })).toBe(true)
    expect(canAccessReplayFlowDetails({ role: 'read', permissions: ['replay.read'] })).toBe(false)
    expect(
      canAccessReplayFlowDetails({
        role: 'write',
        permissions: ['config.write', 'replay.read'],
      }),
    ).toBe(false)
    expect(
      canAccessReplayFlowDetails({
        role: 'write',
        permissions: ['requests.content.read', 'replay.read'],
      }),
    ).toBe(true)
    expect(canManageMCP({ role: 'read', permissions: ['mcp.manage'] })).toBe(true)
  })

  it('maps dashboard routes to their backend read permissions', () => {
    expect(canAccessDashboardPath({ permissions: ['config.read'] }, '/api/router/docs')).toBe(true)
    expect(canAccessDashboardPath({ permissions: ['tools.use'] }, '/api/router/docs')).toBe(false)
    expect(canAccessDashboardPath({ permissions: ['topology.read'] }, '/status')).toBe(true)
    expect(canAccessDashboardPath({ permissions: ['logs.read'] }, '/status')).toBe(false)
    expect(canAccessDashboardPath({ permissions: ['logs.read'] }, '/logs')).toBe(true)
    expect(canAccessDashboardPath({ role: 'read' }, '/logs')).toBe(false)
    expect(canAccessDashboardPath({ role: 'write' }, '/logs')).toBe(true)
    expect(canAccessDashboardPath({ permissions: ['config.read'] }, '/status')).toBe(false)
    expect(canAccessDashboardPath({ permissions: ['replay.read'] }, '/insights/record-1')).toBe(
      true,
    )
    expect(canAccessDashboardPath({ permissions: ['evaluation.read'] }, '/evaluation')).toBe(true)
    expect(canAccessDashboardPath({ permissions: ['mcp.read'] }, '/config/mcp')).toBe(true)
    expect(canAccessDashboardPath({ permissions: ['config.read'] }, '/config/mcp')).toBe(false)
    expect(canAccessDashboardPath({ permissions: ['config.read'] }, '/models')).toBe(true)
    expect(canAccessDashboardPath({ permissions: ['logs.read'] }, '/models')).toBe(false)
    expect(canAccessDashboardPath({ permissions: ['config.read'] }, '/decision-model')).toBe(true)
    expect(canAccessDashboardPath({ permissions: ['topology.read'] }, '/decision-model')).toBe(
      false,
    )
    expect(canAccessDashboardPath({ role: 'read' }, '/topology')).toBe(true)
    expect(canAccessDashboardPath({ role: 'read' }, '/status')).toBe(true)
  })

  it('separates read, write, run, and manage actions', () => {
    expect(canDeployConfig({ permissions: ['config.deploy'] })).toBe(true)
    expect(canDeployConfig({ permissions: ['config.write'] })).toBe(false)
    expect(canWriteEvaluation({ permissions: ['evaluation.write'] })).toBe(true)
    expect(canWriteEvaluation({ permissions: ['evaluation.read'] })).toBe(false)
    expect(canRunEvaluation({ permissions: ['evaluation.run'] })).toBe(true)
    expect(canRunEvaluation({ permissions: ['evaluation.write'] })).toBe(false)
    expect(canManageMCP({ permissions: ['mcp.manage'] })).toBe(true)
    expect(canManageMCP({ permissions: ['mcp.read'] })).toBe(false)
  })

  it('shows feedback controls to all default roles but honors explicit permissions', () => {
    expect(canSubmitFeedback({ role: 'admin' })).toBe(true)
    expect(canSubmitFeedback({ role: 'write' })).toBe(true)
    expect(canSubmitFeedback({ role: 'read' })).toBe(true)
    expect(canSubmitFeedback({ role: 'read', permissions: ['feedback.submit'] })).toBe(true)
    expect(canSubmitFeedback({ role: 'admin', permissions: [] })).toBe(false)
  })

  it('uses effective user permissions for user-management surfaces', () => {
    expect(canViewUsers({ role: 'read', permissions: ['users.view'] })).toBe(true)
    expect(canViewUsers({ role: 'read', permissions: ['users.manage'] })).toBe(true)
    expect(canManageUsers({ role: 'read', permissions: ['users.manage'] })).toBe(true)
    expect(canManageUsers({ role: 'read', permissions: ['users.view'] })).toBe(false)
    expect(canViewUsers({ role: 'admin', permissions: [] })).toBe(false)
    expect(canManageUsers({ role: 'admin', permissions: [] })).toBe(false)
    expect(canViewUsers({ role: 'admin' })).toBe(true)
    expect(canManageUsers({ role: 'admin' })).toBe(true)
  })

  it('lets tools.use call tools and falls back to writers for role-only sessions', () => {
    expect(canUseTools({ role: 'read', permissions: ['tools.use'] })).toBe(true)
    expect(canUseTools({ role: 'admin', permissions: ['mcp.manage'] })).toBe(false)
    expect(canUseTools({ role: 'write' })).toBe(true)
    expect(canUseTools({ role: 'read' })).toBe(false)
  })

  it('opens the Playground to route previews without inference.run', () => {
    const viewer = {
      role: 'viewer',
      permissions: [
        'session.read',
        'config.read',
        'topology.read',
        'replay.read',
        'routing.preview',
      ],
    }
    expect(canPreviewRouting(viewer)).toBe(true)
    expect(canRunInference(viewer)).toBe(false)
    expect(canAccessDashboardPath(viewer, '/playground')).toBe(true)
    expect(
      canAccessDashboardPath({ role: 'viewer', permissions: ['topology.read'] }, '/playground'),
    ).toBe(false)
    expect(canPreviewRouting({ role: 'viewer' })).toBe(true)
    expect(canAccessDashboardPath(viewer, '/observe/requests')).toBe(true)
    expect(canAccessDashboardPath(viewer, '/observe/routing-memory')).toBe(true)
    expect(
      canAccessDashboardPath(
        { role: 'viewer', permissions: ['logs.read'] },
        '/observe/routing-memory',
      ),
    ).toBe(false)
    expect(canAccessDashboardPath(viewer, '/observe/logs')).toBe(false)
    expect(
      canAccessDashboardPath({ role: 'read', permissions: ['inference.run'] }, '/playground'),
    ).toBe(true)
  })
})
