import type { SystemOneDeployment } from './systemOneTargets'

export function endpointHost(endpoint: string | undefined): string {
  if (!endpoint) return ''
  try {
    return new URL(endpoint).host
  } catch {
    return endpoint
  }
}

export function systemOneDeploymentOption(deployment: SystemOneDeployment) {
  const label = deployment.repo?.trim() || deployment.model || deployment.id
  return {
    value: deployment.id,
    label,
    description: [
      ...(label === deployment.id ? [] : [`Deployment: ${deployment.id}`]),
      ...(deployment.external
        ? [
            `External API${deployment.endpoint ? ` at ${endpointHost(deployment.endpoint)}` : ''}`,
            ...(deployment.auth === 'delegated' ? ['your credential'] : []),
          ]
        : [deployment.ready ? 'Ready' : 'Unavailable']),
      `${deployment.question_types.length} question types`,
    ].join(' · '),
  }
}
