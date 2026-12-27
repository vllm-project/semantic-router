package config

// validateVectorStoreConfig runs the same contract at load that the Router
// checks when it opens the store. Read-only preflight preserves environment
// references, so only backend-dependent checks wait until startup expansion.
func validateVectorStoreConfig(c *RouterConfig) error {
	if c.VectorStore == nil {
		return nil
	}
	deferBackend := c.SkipExternalAssetValidation && len(EnvironmentReferenceNames(c.VectorStore.BackendType)) > 0
	return c.VectorStore.validate(deferBackend)
}
