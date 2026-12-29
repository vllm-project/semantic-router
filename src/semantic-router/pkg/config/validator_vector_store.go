package config

// validateVectorStoreConfig runs the same contract at load that the Router
// checks when it opens the store. Read-only preflight preserves environment
// references, so only checks depending on an unresolved value wait until
// startup expansion.
func validateVectorStoreConfig(c *RouterConfig) error {
	if c.VectorStore == nil {
		return nil
	}
	return c.VectorStore.validate(c.SkipExternalAssetValidation)
}
