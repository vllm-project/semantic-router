package auth

import "strings"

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

// searchFoldings returns the search text in both casings the predicates have
// to match. strings.ToLower folds non-ASCII letters, so a query of "JOSÉ"
// still finds the stored "José". asciiLower folds A-Z only and therefore
// matches the SQLite LOWER() output of a value with a non-ASCII capital, so
// "Émile" finds the stored "Émile Zola". Identical foldings are returned once.
func searchFoldings(value string) []string {
	lowered := strings.ToLower(value)
	folded := asciiLower(value)
	if folded == lowered {
		return []string{lowered}
	}
	return []string{lowered, folded}
}
