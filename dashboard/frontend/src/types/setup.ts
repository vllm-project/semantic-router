import type { RouterConfigWarning } from '../utils/configSaveWarnings';
import type { RecipeSetupSelection } from './recipeSetup';

export interface SetupState {
  setupMode: boolean;
  listenerPort: number;
  models: number;
  decisions: number;
  hasModels: boolean;
  hasDecisions: boolean;
  canActivate: boolean;
  /** The recipe `vllm-sr serve --recipe` started, while its models are set up. */
  recipe?: RecipeSetupSelection;
}

export interface SetupValidateResponse {
  valid: boolean;
  config?: Record<string, unknown>;
  models: number;
  decisions: number;
  signals: number;
  canActivate: boolean;
}

export interface SetupActivateResponse {
  status: string;
  setupMode: boolean;
  message?: string;
  /** The document a live-reload activation saved, while the Router syncs it. */
  generated_runtime_hash?: string;
  /** Keys the save moved into the key Secret or kept as written. */
  warnings?: RouterConfigWarning[];
}

export interface SetupImportRemoteResponse {
  config: Record<string, unknown>;
  models: number;
  decisions: number;
  signals: number;
  canActivate: boolean;
  sourceUrl: string;
}
