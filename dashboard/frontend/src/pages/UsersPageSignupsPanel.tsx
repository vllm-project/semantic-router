import { useCallback, useEffect, useMemo, useState } from 'react'
import { Trash2, UserRoundPlus } from 'lucide-react'

import ConfirmDialog from '../components/ConfirmDialog'
import {
  Alert,
  Badge,
  Button,
  BulkBar,
  DataTable,
  DataToolbar,
  EmptyState,
  Switch,
  Tooltip,
  toast,
  type Column,
} from '../ui'
import { ROLE_META, absoluteTime, relativeTime, responseText } from './usersPageSupport'

export interface DashboardSignup {
  id: string
  email: string
  name: string
  role: string
  status: string
  createdAt: number
  lastLoginAt?: number
  network: string
  emailVerified: boolean
}

interface SignupSettings {
  open: boolean
  configuredOpen: boolean
  powBits: number
  perNetworkHour: number
  perNetworkDay: number
  dailyLimit: number
  domains: string[] | null
}

const limitText = (value: number) => (value > 0 ? value.toLocaleString() : 'no limit')

/** Accounts people made for themselves on the login page: who they are, when, from which network, and removal. */
export default function UsersPageSignupsPanel({ onChanged }: { onChanged?: () => void }) {
  const [signups, setSignups] = useState<DashboardSignup[]>([])
  const [total, setTotal] = useState(0)
  const [lastDay, setLastDay] = useState(0)
  const [settings, setSettings] = useState<SignupSettings | null>(null)
  const [search, setSearch] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [removing, setRemoving] = useState<DashboardSignup[] | null>(null)
  const [removePending, setRemovePending] = useState(false)
  const [togglePending, setTogglePending] = useState(false)

  const load = useCallback(
    async (signal?: AbortSignal) => {
      try {
        const query = new URLSearchParams({ limit: '200' })
        if (search.trim()) query.set('search', search.trim())
        const [listResponse, settingsResponse] = await Promise.all([
          fetch(`/api/admin/signups?${query}`, { signal }),
          fetch('/api/admin/signup-settings', { signal }),
        ])
        if (!listResponse.ok) throw new Error(await responseText(listResponse))
        if (!settingsResponse.ok) throw new Error(await responseText(settingsResponse))
        const list = (await listResponse.json()) as {
          signups: DashboardSignup[]
          total: number
          lastDay: number
        }
        setSignups(list.signups ?? [])
        setTotal(list.total)
        setLastDay(list.lastDay)
        setSettings((await settingsResponse.json()) as SignupSettings)
        setError(null)
      } catch (cause) {
        if (cause instanceof DOMException && cause.name === 'AbortError') return
        setError(cause instanceof Error ? cause.message : 'Could not load sign-ups.')
      } finally {
        if (!signal?.aborted) setLoading(false)
      }
    },
    [search],
  )

  useEffect(() => {
    const controller = new AbortController()
    const timer = window.setTimeout(() => void load(controller.signal), 200)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [load])

  const setOpen = async (open: boolean) => {
    setTogglePending(true)
    try {
      const response = await fetch('/api/admin/signup-settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ open }),
      })
      if (!response.ok) throw new Error(await responseText(response))
      setSettings((await response.json()) as SignupSettings)
      toast(open ? 'Sign-up is open' : 'Sign-up is closed')
    } catch (cause) {
      toast.error('Sign-up was not changed', {
        description: cause instanceof Error ? cause.message : String(cause),
      })
    } finally {
      setTogglePending(false)
    }
  }

  const remove = async () => {
    if (!removing) return
    setRemovePending(true)
    try {
      const response = await fetch('/api/admin/signups', {
        method: 'DELETE',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ids: removing.map((signup) => signup.id) }),
      })
      if (!response.ok) throw new Error(await responseText(response))
      const payload = (await response.json()) as { removed: number }
      toast(`${payload.removed} ${payload.removed === 1 ? 'account' : 'accounts'} removed`)
      setRemoving(null)
      setSelected(new Set())
      void load()
      onChanged?.()
    } catch (cause) {
      toast.error('Nothing was removed', {
        description: cause instanceof Error ? cause.message : String(cause),
      })
    } finally {
      setRemovePending(false)
    }
  }

  const columns = useMemo<Column<DashboardSignup>[]>(
    () => [
      {
        id: 'identity',
        header: 'Account',
        sortValue: (row) => row.email,
        cell: (row) => (
          <span className="flex min-w-0 flex-col">
            <span className="truncate text-[13px] font-medium">{row.name}</span>
            <span className="flex min-w-0 items-center gap-1.5 truncate text-xs text-subtle-foreground">
              {row.email}
              {row.emailVerified ? null : (
                <Tooltip content="No email was sent; the address is only the name this account signs in with.">
                  <span className="rounded border border-border px-1 text-[10.5px] uppercase tracking-wide">
                    Unverified
                  </span>
                </Tooltip>
              )}
            </span>
          </span>
        ),
      },
      {
        id: 'role',
        header: 'Role',
        cell: (row) => (
          <Badge tone={ROLE_META[row.role]?.tone ?? 'neutral'}>
            {ROLE_META[row.role]?.label ?? row.role}
          </Badge>
        ),
      },
      {
        id: 'network',
        header: 'Network',
        hideBelow: 'lg',
        sortValue: (row) => row.network,
        cell: (row) => (
          <Tooltip content="A keyed hash of the network it signed up from: equal values share a network. The address is not kept.">
            <button
              type="button"
              className="font-mono text-xs text-muted-foreground hover:text-foreground"
              onClick={() => setSearch(row.network)}
            >
              {row.network.slice(0, 8)}
            </button>
          </Tooltip>
        ),
      },
      {
        id: 'created',
        header: 'Signed up',
        sortValue: (row) => row.createdAt,
        cell: (row) => (
          <span className="text-xs text-muted-foreground" title={absoluteTime(row.createdAt)}>
            {relativeTime(row.createdAt)}
          </span>
        ),
      },
      {
        id: 'login',
        header: 'Last sign-in',
        hideBelow: 'md',
        sortValue: (row) => row.lastLoginAt ?? 0,
        cell: (row) => (
          <span className="text-xs text-muted-foreground">{relativeTime(row.lastLoginAt)}</span>
        ),
      },
    ],
    [],
  )

  const selectedSignups = signups.filter((signup) => selected.has(signup.id))

  return (
    <div className="flex flex-col gap-3">
      {error ? (
        <Alert tone="danger" title="Sign-ups could not be loaded">
          {error}
        </Alert>
      ) : null}
      {settings ? (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-surface-subtle px-4 py-3">
          <div className="flex min-w-0 flex-col gap-0.5">
            <span className="text-[13px] font-medium">Self-service sign-up</span>
            <span className="text-xs text-muted-foreground">
              New accounts are viewers. Each sign-up pays a {settings.powBits}-bit proof of work;
              per network {limitText(settings.perNetworkHour)} an hour and{' '}
              {limitText(settings.perNetworkDay)} a day; in all {limitText(settings.dailyLimit)} a
              day.
              {settings.open !== settings.configuredOpen
                ? ' Changed here from the deployment’s setting.'
                : ''}
            </span>
          </div>
          <label className="flex items-center gap-2 text-[13px]">
            {settings.open ? 'Open' : 'Closed'}
            <Switch
              checked={settings.open}
              disabled={togglePending}
              onCheckedChange={(checked) => void setOpen(checked)}
              aria-label="Allow self-service sign-up"
            />
          </label>
        </div>
      ) : null}
      <div>
        <DataToolbar
          search={search}
          onSearchChange={setSearch}
          placeholder="Search email, name or network…"
          actions={
            <span className="text-xs text-muted-foreground">
              <span className="tabular">{lastDay}</span> in the last day ·{' '}
              <span className="tabular">{total}</span> total
            </span>
          }
        />
        <DataTable
          data={signups}
          columns={columns}
          getRowId={(row) => row.id}
          loading={loading && signups.length === 0}
          selectable
          selected={selected}
          onSelectedChange={setSelected}
          empty={
            <EmptyState
              compact
              icon={UserRoundPlus}
              tone="slate"
              title={search ? 'No sign-ups match' : 'No sign-ups yet'}
              description={
                search
                  ? 'Clear the search to see every account people made themselves.'
                  : 'Accounts people make on the login page show up here.'
              }
            />
          }
        />
      </div>
      <p className="text-xs text-subtle-foreground">
        Removing an account signs it out and deletes it; the sign-up still counts against its
        network’s limit for a day. To give someone more access, change the role on the Users tab.
      </p>

      <BulkBar count={selectedSignups.length} onClear={() => setSelected(new Set())}>
        <Button variant="destructive-ghost" size="sm" onClick={() => setRemoving(selectedSignups)}>
          <Trash2 />
          Remove
        </Button>
      </BulkBar>

      <ConfirmDialog
        isOpen={removing !== null}
        title={
          removing?.length === 1
            ? `Remove ${removing[0].email}?`
            : `Remove ${removing?.length ?? 0} accounts?`
        }
        description="They are signed out and can no longer sign in. Anyone can sign up again while sign-up is open."
        confirmLabel="Remove"
        tone="danger"
        pending={removePending}
        onCancel={() => setRemoving(null)}
        onConfirm={remove}
      />
    </div>
  )
}
