package config

// validateVectorStoreConfig runs the same contract at load that the Router
// checks when it opens the store, so a file that loads is a file that starts.
func validateVectorStoreConfig(c *RouterConfig) error {
	if c.VectorStore == nil {
		return nil
	}
	return c.VectorStore.Validate()
}
