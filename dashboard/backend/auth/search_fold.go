package auth

// asciiLower folds only the ASCII letters A-Z, like SQLite's built-in LOWER()
// that the list search predicates apply to their columns. strings.ToLower
// folds non-ASCII letters too, so a query of "Émile" became "émile" and no
// longer matched LOWER(name) = "Émile zola".
func asciiLower(value string) string {
	buf := []byte(value)
	for index, char := range buf {
		if char >= 'A' && char <= 'Z' {
			buf[index] = char + ('a' - 'A')
		}
	}
	return string(buf)
}
