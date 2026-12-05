import SignupPowWorker from './signupPow.worker?worker'

export interface SignupInfo {
  open: boolean
  role: string
  domains: string[] | null
  powBits: number
  minPasswordLength: number
  maxPasswordBytes: number
  emailVerified: boolean
  challengeTtlSeconds: number
}

export interface SignupChallenge {
  challenge: string
  difficulty: number
  algorithm: string
  expiresAt: string
}

export interface PasswordRule {
  id: string
  label: string
  met: boolean
}

/** The rules the server applies to a sign-up's password, checked as the visitor types. */
export function signupPasswordRules(
  email: string,
  password: string,
  info: Pick<SignupInfo, 'minPasswordLength' | 'maxPasswordBytes'>,
): PasswordRule[] {
  const lower = password.toLowerCase()
  const local = email.trim().toLowerCase().split('@')[0] ?? ''
  const bytes = new TextEncoder().encode(password).length
  return [
    {
      id: 'length',
      label: `${info.minPasswordLength} characters or more`,
      met: [...password].length >= info.minPasswordLength && bytes <= info.maxPasswordBytes,
    },
    {
      id: 'email',
      label: 'Not your email or its name',
      met:
        password.length > 0 &&
        lower !== email.trim().toLowerCase() &&
        !(local.length >= 4 && lower.includes(local)),
    },
    {
      id: 'repeat',
      label: 'Not one repeated character',
      met: password.length > 0 && new Set([...password]).size > 1,
    },
  ]
}

export function emailDomainAllowed(email: string, domains: string[] | null | undefined): boolean {
  if (!domains || domains.length === 0) return true
  const domain = email.trim().toLowerCase().split('@')[1] ?? ''
  return domains.some((allowed) => domain === allowed || domain.endsWith(`.${allowed}`))
}

/** Solves a challenge in a worker; `onProgress` gets the nonces tried so far. */
export function solveChallengeInWorker(
  challenge: SignupChallenge,
  onProgress: (tried: number) => void,
  signal?: AbortSignal,
): Promise<string> {
  return new Promise((resolve, reject) => {
    const worker = new SignupPowWorker()
    const stop = () => {
      worker.terminate()
      reject(new DOMException('The check was cancelled.', 'AbortError'))
    }
    signal?.addEventListener('abort', stop, { once: true })
    worker.onmessage = (event: MessageEvent<{ nonce?: string; tried: number }>) => {
      onProgress(event.data.tried)
      if (event.data.nonce !== undefined) {
        signal?.removeEventListener('abort', stop)
        worker.terminate()
        resolve(event.data.nonce)
      }
    }
    worker.onerror = (event) => {
      signal?.removeEventListener('abort', stop)
      worker.terminate()
      reject(new Error(event.message || 'The browser check failed.'))
    }
    worker.postMessage({ challenge: challenge.challenge, difficulty: challenge.difficulty })
  })
}

export async function readSignupError(response: Response, fallback: string): Promise<string> {
  try {
    const payload = (await response.json()) as { message?: string }
    if (payload?.message) return payload.message
  } catch {
    // The body was not JSON.
  }
  return fallback
}
