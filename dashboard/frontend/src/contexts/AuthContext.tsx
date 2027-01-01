import React, {
  createContext,
  ReactNode,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from 'react'
import {
  installAuthenticatedFetch,
  normalizeAuthToken,
  UNAUTHORIZED_EVENT,
} from '../utils/authFetch'
import {
  authSessionAccessKey,
  authUserAccessSnapshot,
  fetchCurrentAuthUser,
  hasAuthenticatedSession,
  type AuthUser,
} from './authSession'
import {
  clearDashboardObservations,
  invalidateDashboardObservations,
} from '../utils/dashboardObservationCache'
import { clearAuthenticatedCaches } from '../utils/authenticatedCache'

interface AuthContextValue {
  token: string | null
  user: AuthUser | null
  isLoading: boolean
  isAuthenticated: boolean
  sessionError: string | null
  login: (email: string, password: string) => Promise<void>
  setSession: (token: string, user?: AuthUser | null) => void
  logout: () => void
  refreshSession: () => Promise<void>
  accessKey: string
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined)

const readErrorMessage = async (response: Response): Promise<string> => {
  const body = await response.text()
  if (!body) {
    return `HTTP ${response.status}: ${response.statusText}`
  }

  try {
    const payload = JSON.parse(body) as { message?: string; error?: string }
    return payload.message ?? payload.error ?? body
  } catch {
    return body
  }
}

installAuthenticatedFetch()

export const AuthProvider: React.FC<{ children: ReactNode }> = ({ children }) => {
  // The session lives in the HttpOnly cookie, which we cannot read; /api/auth/me answers
  // whether we are logged in. `token` is state only for the moment between a successful
  // login response and the refresh that confirms it.
  const [token, setToken] = useState<string | null>(null)
  const [user, setUser] = useState<AuthUser | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [sessionError, setSessionError] = useState<string | null>(null)
  const userAccessSnapshot = useRef(authUserAccessSnapshot(null))
  const accessKey = authSessionAccessKey(token, user)

  // The server's clearAuthSessionCookie on logout is what actually ends the session.
  const clearSession = useCallback(() => {
    clearAuthenticatedCaches()
    userAccessSnapshot.current = authUserAccessSnapshot(null)
    setToken(null)
    setUser(null)
    setSessionError(null)
  }, [])

  const setSession = useCallback((nextToken: string, nextUser?: AuthUser | null) => {
    clearAuthenticatedCaches()
    const validToken = normalizeAuthToken(nextToken)
    const validUser = validToken ? (nextUser ?? null) : null
    userAccessSnapshot.current = authUserAccessSnapshot(validUser)
    if (validToken) invalidateDashboardObservations()
    setToken(validToken)
    setUser(validUser)
    setSessionError(null)
  }, [])

  const refreshSession = useCallback(async () => {
    setIsLoading(true)
    try {
      const result = await fetchCurrentAuthUser()
      if (result.status === 'unauthenticated') {
        clearSession()
        return
      }
      if (result.status === 'unavailable') {
        setSessionError(result.message)
        return
      }
      const nextAccessSnapshot = authUserAccessSnapshot(result.user)
      if (nextAccessSnapshot !== userAccessSnapshot.current) {
        clearAuthenticatedCaches()
      } else {
        clearDashboardObservations()
      }
      userAccessSnapshot.current = nextAccessSnapshot
      invalidateDashboardObservations()
      setUser(result.user)
      setSessionError(null)
    } finally {
      setIsLoading(false)
    }
  }, [clearSession])

  // Unconditional: `token` is always null on mount now, so gating this on it would mean
  // never asking the server and never seeing an existing cookie session.
  useEffect(() => {
    void refreshSession()
  }, [refreshSession])

  useEffect(() => {
    const changed = () => invalidateDashboardObservations()
    window.addEventListener('config-deployed', changed)
    window.addEventListener('instance-deployed', changed)
    return () => {
      window.removeEventListener('config-deployed', changed)
      window.removeEventListener('instance-deployed', changed)
    }
  }, [])

  useEffect(() => {
    const handleUnauthorized = () => {
      clearSession()
      setIsLoading(false)
    }

    window.addEventListener(UNAUTHORIZED_EVENT, handleUnauthorized)
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, handleUnauthorized)
  }, [clearSession])

  const login = async (email: string, password: string) => {
    setIsLoading(true)
    try {
      const response = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password }),
      })

      if (!response.ok) {
        throw new Error(await readErrorMessage(response))
      }

      const payload = (await response.json()) as { token: string; user?: AuthUser }
      const nextToken = normalizeAuthToken(payload.token)
      if (!nextToken) {
        throw new Error('Login response did not include a valid session token')
      }
      setSession(nextToken, payload.user ?? null)
    } finally {
      setIsLoading(false)
    }
  }

  const logout = () => {
    void fetch('/api/auth/logout', { method: 'POST', keepalive: true }).catch(() => {
      // Local logout should still complete if the server session clear cannot be reached.
    })
    clearSession()
  }

  return (
    <AuthContext.Provider
      value={{
        token,
        user,
        isLoading,
        isAuthenticated: hasAuthenticatedSession(token, user),
        sessionError,
        login,
        setSession,
        logout,
        refreshSession,
        accessKey,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export const useAuth = (): AuthContextValue => {
  const value = useContext(AuthContext)
  if (!value) {
    throw new Error('useAuth must be used within an AuthProvider')
  }
  return value
}

/** The signed-in user, or null outside an AuthProvider, for views that only adapt to who is looking. */
export const useAuthUser = (): AuthContextValue['user'] | null =>
  useContext(AuthContext)?.user ?? null
