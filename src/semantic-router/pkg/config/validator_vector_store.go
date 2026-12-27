package config

// validateVectorStoreConfig runs the same contract at load that the Router
// checks when it opens the store. Read-only preflight preserves environment
// references, so only checks depending on an unresolved store selection wait
// until startup expansion.
func validateVectorStoreConfig(c *RouterConfig) error {
	if c.VectorStore == nil {
		return nil
	}
	deferBackend := c.SkipExternalAssetValidation && len(EnvironmentReferenceNames(c.VectorStore.BackendType)) > 0
	deferMetadata := c.SkipExternalAssetValidation && len(EnvironmentReferenceNames(c.VectorStore.MetadataStore)) > 0
	return c.VectorStore.validate(deferBackend, deferMetadata)
}
