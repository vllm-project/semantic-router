import { LogIn } from 'lucide-react'

import { buttonVariants, cn } from '../ui'
import { ssoStartUrl, type SsoInfo } from './ssoSupport'

/** The single sign-on button: a link to the dashboard's OIDC start. */
export default function SsoSignIn({
  info,
  next,
  primary,
}: {
  info: SsoInfo
  next: string | null
  primary: boolean
}) {
  return (
    <a
      href={ssoStartUrl(next)}
      className={cn(
        buttonVariants({ size: 'lg', variant: primary ? 'default' : 'outline' }),
        'w-full',
      )}
      data-testid="sso-sign-in"
    >
      {info.logoUrl ? (
        <img src={info.logoUrl} alt="" className="size-4 shrink-0 object-contain" />
      ) : (
        <LogIn />
      )}
      Sign in with {info.label ?? 'single sign-on'}
    </a>
  )
}
