import React, { FormEvent, useEffect, useRef, useState } from 'react'
import { AnimatePresence } from 'framer-motion'
import { Mail } from 'lucide-react'

import { AuthCard, AuthCardHeader, AuthError, AuthSwitch } from '../components/AuthBackdrop'
import PasswordInput from '../components/PasswordInput'
import { Button, Field, InputGroup, Label } from '../ui'
import {
  SignupError,
  createAccount,
  createProofPrefetch,
  emailDomainAllowed,
  passwordProblem,
  signupErrorMessage,
  type SignupInfo,
} from './signupSupport'

type CreatedUser = Awaited<ReturnType<typeof createAccount>>['user']

interface SignupCardProps {
  info: SignupInfo
  onCreated: (token: string, user: CreatedUser) => Promise<void>
  onSignIn: (email: string) => void
}

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/

const SignupCard: React.FC<SignupCardProps> = ({ info, onCreated, onSignIn }) => {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<{
    message: string
    field: 'email' | 'password' | null
    signIn?: boolean
  } | null>(null)
  const proof = useRef(createProofPrefetch())

  useEffect(() => proof.current.warm(), [])

  const emailProblem = (value: string) => {
    if (!EMAIL_PATTERN.test(value.trim())) return 'Enter a valid email address.'
    if (!emailDomainAllowed(value, info.domains)) {
      return `Use your ${(info.domains ?? [])[0]} email address.`
    }
    return null
  }

  const onPasswordBlur = () => {
    if (!password) return
    const problem = passwordProblem(email, password, info)
    setError(problem ? { message: problem, field: 'password' } : null)
  }

  const onSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const address = email.trim()
    const problem = emailProblem(address)
    if (problem) return setError({ message: problem, field: 'email' })
    const weak = passwordProblem(address, password, info)
    if (weak) return setError({ message: weak, field: 'password' })
    setError(null)
    setPending(true)
    try {
      let created
      try {
        created = await createAccount(address, password, await proof.current.take())
      } catch (err) {
        if (!(err instanceof SignupError) || err.code !== 'invalid_proof') throw err
        created = await createAccount(address, password, await proof.current.take())
      }
      await onCreated(created.token, created.user)
    } catch (err) {
      const code = err instanceof SignupError ? err.code : ''
      setError({
        message: signupErrorMessage(code),
        field:
          code === 'email_taken' || code === 'invalid_identity'
            ? 'email'
            : code === 'weak_password'
              ? 'password'
              : null,
        signIn: code === 'email_taken',
      })
      setPending(false)
      proof.current.warm()
    }
  }

  return (
    <AuthCard>
      <AuthCardHeader
        title="Create your account"
        description="Get started with vLLM Semantic Router"
      />
      <form
        className="flex flex-col gap-4"
        onSubmit={onSubmit}
        autoComplete="on"
        noValidate
        aria-busy={pending || undefined}
      >
        <Field label="Email" htmlFor="signup-email">
          <InputGroup
            id="signup-email"
            type="email"
            name="email"
            autoComplete="username"
            value={email}
            onChange={(event) => {
              setEmail(event.target.value)
              proof.current.warm()
            }}
            placeholder="you@example.com"
            leading={<Mail />}
            className="h-10"
            aria-invalid={error?.field === 'email' || undefined}
            aria-describedby={error?.field === 'email' ? 'signup-error' : undefined}
            disabled={pending}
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
            onBlur={onPasswordBlur}
            placeholder={`At least ${info.minPasswordLength} characters`}
            aria-invalid={error?.field === 'password' || undefined}
            aria-describedby={error?.field === 'password' ? 'signup-error' : undefined}
            disabled={pending}
            required
          />
        </div>

        <AnimatePresence initial={false}>
          {error ? (
            <AuthError key="error">
              <span id="signup-error">
                {error.message}
                {error.signIn ? (
                  <>
                    {' '}
                    <button
                      type="button"
                      className="font-medium underline underline-offset-2"
                      onClick={() => onSignIn(email.trim())}
                    >
                      Sign in instead
                    </button>
                  </>
                ) : null}
              </span>
            </AuthError>
          ) : null}
        </AnimatePresence>

        <Button
          type="submit"
          size="lg"
          className="mt-1 w-full"
          loading={pending}
          disabled={pending}
        >
          {pending ? 'Creating account…' : 'Create account'}
        </Button>
      </form>
      <AuthSwitch
        prompt="Already have an account?"
        action="Sign in"
        onClick={() => onSignIn(email.trim())}
      />
    </AuthCard>
  )
}

export default SignupCard
