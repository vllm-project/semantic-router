import { useState } from 'react'

import { useSetup } from '../contexts/SetupContext'
import RecipeSetupPage from './RecipeSetupPage'
import SetupWizardPage from './SetupWizardPage'

/** First-run setup: a recipe's setup after `vllm-sr serve --recipe`, else the wizard. */
export default function SetupPage() {
  const { setupState } = useSetup()
  // Kept once seen, so the recipe's connect page stays after activation ends the setup.
  const [recipe] = useState(() => setupState?.recipe ?? null)
  return recipe || setupState?.recipe ? <RecipeSetupPage /> : <SetupWizardPage />
}
