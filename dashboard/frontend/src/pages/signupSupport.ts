import SignupPowWorker from './signupPow.worker?worker'

export interface SignupInfo {
  open: boolean
  domains: string[] | null
  powBits: number
  minPasswordLength: number
  maxPasswordBytes: number
  challengeTtlSeconds: number
}

export interface SignupChallenge {
  challenge: string
  difficulty: number
  expiresAt: string
}

export interface SolvedChallenge {
  challenge: string
  nonce: string
  expiresAt: number
}

/** The first password rule the server would refuse, in a few words, or null. */
export function passwordProblem(
  email: string,
  password: string,
  info: Pick<SignupInfo, 'minPasswordLength' | 'maxPasswordBytes'>,
): string | null {
  const lower = password.toLowerCase()
  const address = email.trim().toLowerCase()
  const local = address.split('@')[0] ?? ''
  if ([...password].length < info.minPasswordLength) {
    return `Use at least ${info.minPasswordLength} characters.`
  }
  if (new TextEncoder().encode(password).length > info.maxPasswordBytes) {
    return 'Use a shorter password.'
  }
  if (lower === address || (local.length >= 4 && lower.includes(local))) {
    return 'Don’t use your email in the password.'
  }
  if (new Set([...password]).size === 1) {
    return 'Choose a stronger password.'
  }
  return null
}

export function emailDomainAllowed(email: string, domains: string[] | null | undefined): boolean {
  if (!domains || domains.length === 0) return true
  const domain = email.trim().toLowerCase().split('@')[1] ?? ''
  return domains.some((allowed) => domain === allowed || domain.endsWith(`.${allowed}`))
}

function solveInWorker(challenge: SignupChallenge): Promise<string> {
  return new Promise((resolve, reject) => {
    const worker = new SignupPowWorker()
    worker.onmessage = (event: MessageEvent<{ nonce?: string }>) => {
      if (event.data.nonce !== undefined) {
        worker.terminate()
        resolve(event.data.nonce)
      }
    }
    worker.onerror = (event) => {
      worker.terminate()
      reject(new Error(event.message || 'worker failed'))
    }
    worker.postMessage({ challenge: challenge.challenge, difficulty: challenge.difficulty })
  })
}

async function fetchAndSolve(): Promise<SolvedChallenge> {
  const response = await fetch('/api/auth/signup/challenge', { method: 'POST' })
  if (!response.ok) throw new SignupError(response.status, await errorCode(response))
  const challenge = (await response.json()) as SignupChallenge
  const nonce = await solveInWorker(challenge)
  return { challenge: challenge.challenge, nonce, expiresAt: Date.parse(challenge.expiresAt) }
}

/**
 * Starts the sign-up's proof of work as soon as the form opens, so that
 * submitting rarely waits for it. A solved challenge is used once.
 */
export function createProofPrefetch() {
  let pending: Promise<SolvedChallenge> | null = null
  const start = () => {
    pending = fetchAndSolve()
    pending.catch(() => {
      pending = null
    })
    return pending
  }
  return {
    warm() {
      if (!pending) start()
    },
    async take(): Promise<SolvedChallenge> {
      let solved = await (pending ?? start())
      if (solved.expiresAt - Date.now() < 15_000) solved = await start()
      pending = null
      return solved
    },
  }
}

export class SignupError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
  ) {
    super(code)
  }
}

async function errorCode(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as { error?: string }
    return payload?.error ?? ''
  } catch {
    return ''
  }
}

/** Creates the account with a solved challenge; throws SignupError with the server's code. */
export async function createAccount(email: string, password: string, solved: SolvedChallenge) {
  const response = await fetch('/api/auth/signup/account', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password, challenge: solved.challenge, nonce: solved.nonce }),
  })
  if (!response.ok) throw new SignupError(response.status, await errorCode(response))
  return (await response.json()) as {
    token: string
    user: { id: string; email: string; name: string; role?: string; permissions?: string[] }
  }
}

/** A short message for a sign-up the server refused. */
export function signupErrorMessage(code: string): string {
  switch (code) {
    case 'email_taken':
      return 'That email already has an account.'
    case 'weak_password':
      return 'Choose a stronger password.'
    case 'invalid_identity':
      return 'Enter a valid email address.'
    case 'signup_limited':
      return 'Too many new accounts right now. Try again later.'
    case 'signup_closed':
      return 'New accounts are paused right now.'
    default:
      return 'Something went wrong. Try again.'
  }
}
