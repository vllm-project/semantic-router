import React, { FormEvent, useEffect, useRef, useState } from 'react'
import { AnimatePresence } from 'framer-motion'
import { ArrowLeft, ArrowRight, Check, Eye, Mail, UserRound } from 'lucide-react'

import { AuthCard, AuthCardHeader, AuthError } from '../components/AuthBackdrop'
import PasswordInput from '../components/PasswordInput'
import { Button, Field, InputGroup, Label, cn } from '../ui'
import {
  emailDomainAllowed,
  readSignupError,
  signupPasswordRules,
  solveChallengeInWorker,
  type SignupChallenge,
  type SignupInfo,
} from './signupSupport'

type Phase = 'form' | 'checking' | 'creating'

interface SignupCardProps {
  info: SignupInfo
  onCreated: (
    token: string,
    user: { id: string; email: string; name: string; role?: string; permissions?: string[] },
  ) => Promise<void>
  onBack: () => void
}

/** Self-service sign-up for a viewer account, paid for with a short proof of work in the browser. */
const SignupCard: React.FC<SignupCardProps> = ({ info, onCreated, onBack }) => {
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [phase, setPhase] = useState<Phase>('form')
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState('')
  const [invalidField, setInvalidField] = useState<'email' | 'password' | null>(null)
  const abort = useRef<AbortController | null>(null)

  useEffect(() => () => abort.current?.abort(), [])

  const rules = signupPasswordRules(email, password, info)
  const expectedTries = 2 ** info.powBits
  const busy = phase !== 'form'

  const fail = (message: string, field: 'email' | 'password' | null = null) => {
    setError(message)
    setInvalidField(field)
    setPhase('form')
  }

  const onSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const trimmedEmail = email.trim()
    if (!trimmedEmail.includes('@')) return fail('Enter your email address.', 'email')
    if (!emailDomainAllowed(trimmedEmail, info.domains)) {
      return fail(`Sign up with an address at ${(info.domains ?? []).join(' or ')}.`, 'email')
    }
    if (rules.some((rule) => !rule.met))
      return fail('Choose a password that meets every rule below.', 'password')
    setError('')
    setInvalidField(null)
    setProgress(0)
    setPhase('checking')
    abort.current?.abort()
    const controller = new AbortController()
    abort.current = controller
    try {
      const challengeResponse = await fetch('/api/auth/signup/challenge', { method: 'POST' })
      if (!challengeResponse.ok) {
        return fail(await readSignupError(challengeResponse, 'Sign-up is unavailable right now.'))
      }
      const challenge = (await challengeResponse.json()) as SignupChallenge
      const nonce = await solveChallengeInWorker(challenge, setProgress, controller.signal)
      setPhase('creating')
      const response = await fetch('/api/auth/signup/account', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email: trimmedEmail,
          name: name.trim(),
          password,
          challenge: challenge.challenge,
          nonce,
        }),
      })
      if (!response.ok) {
        const message = await readSignupError(response, `Sign-up failed (${response.status}).`)
        return fail(message, response.status === 409 ? 'email' : null)
      }
      const payload = (await response.json()) as {
        token: string
        user: Parameters<SignupCardProps['onCreated']>[1]
      }
      await onCreated(payload.token, payload.user)
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return
      fail(err instanceof Error ? err.message : 'Sign-up failed.')
    }
  }

  return (
    <AuthCard
      note={
        info.emailVerified
          ? undefined
          : 'No email is sent and the address is not verified: it is only the name you sign in with. If you forget the password, ask an administrator.'
      }
    >
      <AuthCardHeader
        title="Create a viewer account"
        description="See this deployment’s configuration, routing and aggregate results."
      />

      <div className="-mt-2 mb-5 flex items-start gap-2.5 rounded-lg border border-border bg-surface-subtle px-3.5 py-3 text-xs leading-relaxed text-muted-foreground">
        <Eye className="mt-0.5 size-4 shrink-0 text-subtle-foreground" aria-hidden="true" />
        <span>
          Viewers never see what requests contained (prompts, answers, tool calls) and cannot change
          anything. An administrator can give you more access.
        </span>
      </div>

      <form
        className="flex flex-col gap-4"
        onSubmit={onSubmit}
        autoComplete="on"
        noValidate
        aria-busy={busy || undefined}
      >
        <Field label="Name (optional)" htmlFor="signup-name">
          <InputGroup
            id="signup-name"
            type="text"
            name="name"
            autoComplete="name"
            maxLength={80}
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder="Ada Lovelace"
            leading={<UserRound />}
            className="h-10"
            disabled={busy}
          />
        </Field>
        <Field label="Email" htmlFor="signup-email">
          <InputGroup
            id="signup-email"
            type="email"
            name="email"
            autoComplete="username"
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            placeholder="you@example.com"
            leading={<Mail />}
            className="h-10"
            aria-invalid={invalidField === 'email' || undefined}
            disabled={busy}
            autoFocus
            required
          />
        </Field>
        <div className="grid gap-1.5">
          <Label htmlFor="signup-password">Password</Label>
          <PasswordInput
            id="signup-password"
            name="new-password"
            autoComplete="new-password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            placeholder={`${info.minPasswordLength} characters or more`}
            aria-invalid={invalidField === 'password' || undefined}
            aria-describedby="signup-password-rules"
            disabled={busy}
            required
          />
          <ul id="signup-password-rules" className="mt-1 grid gap-1" aria-label="Password rules">
            {rules.map((rule) => (
              <li
                key={rule.id}
                className={cn(
                  'flex items-center gap-1.5 text-xs',
                  rule.met ? 'text-success-foreground' : 'text-subtle-foreground',
                )}
              >
                <Check
                  className={cn('size-3.5', rule.met ? 'opacity-100' : 'opacity-30')}
                  aria-hidden="true"
                />
                {rule.label}
                <span className="sr-only">{rule.met ? '(met)' : '(not met)'}</span>
              </li>
            ))}
          </ul>
        </div>

        <AnimatePresence initial={false}>
          {error ? <AuthError key="error">{error}</AuthError> : null}
        </AnimatePresence>

        {phase === 'checking' ? (
          <div className="grid gap-1.5" role="status">
            <div className="h-1 overflow-hidden rounded-full bg-muted">
              <div
                className="h-full rounded-full bg-primary transition-[width] duration-300"
                style={{ width: `${Math.min(95, (progress / expectedTries) * 70)}%` }}
              />
            </div>
            <span className="text-xs text-subtle-foreground">
              Checking this browser, a few seconds of work that keeps automated sign-ups out…
            </span>
          </div>
        ) : null}

        <div className="mt-1 flex items-center gap-2">
          <Button type="button" variant="ghost" size="lg" disabled={busy} onClick={onBack}>
            <ArrowLeft />
            Sign in
          </Button>
          <Button type="submit" size="lg" className="flex-1" loading={busy} disabled={busy}>
            {phase === 'checking'
              ? 'Checking…'
              : phase === 'creating'
                ? 'Creating account…'
                : 'Create account'}
            {busy ? null : <ArrowRight />}
          </Button>
        </div>
      </form>
    </AuthCard>
  )
}

export default SignupCard
