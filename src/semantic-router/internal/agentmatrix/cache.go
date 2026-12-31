package agentmatrix

import (
	"crypto/sha256"
	"strings"
)

// promptCache is what a provider holds of the prompts one model read.
type promptCache interface {
	// serve takes a prompt and returns how many of its characters the provider
	// reads from its cache, and how many it holds for the next request.
	serve(prompt Prompt) (read, kept int)
}

// prefix is a beginning of a prompt that is made of whole pieces: its digest
// and its length.
type prefix struct {
	digest [sha256.Size]byte
	length int
}

func prefixesOf(prompt Prompt) []prefix {
	out := make([]prefix, len(prompt))
	var last prefix
	for index, piece := range prompt {
		last = prefix{digest: sha256.Sum256(append(last.digest[:], piece.Text...)), length: last.length + len(piece.Text)}
		out[index] = last
	}
	return out
}

// markedCache is Anthropic's: it writes a prefix only where the request marks
// its end, and looks for one from each mark back over at most 20 blocks, a run
// of calls or of results counting as one. Shorter prompts than the model's
// minimum are not cached:
// https://platform.claude.com/docs/en/build-with-claude/prompt-caching#how-automatic-prefix-checking-works
type markedCache struct {
	held    map[[sha256.Size]byte]bool
	minimum int // in tokens
}

const markedLookback = 20

func (cache *markedCache) serve(prompt Prompt) (read, kept int) {
	ends := prefixesOf(prompt)
	for index, piece := range prompt {
		if !piece.marked {
			continue
		}
		steps := 0
		for back := index; back >= 0 && steps < markedLookback; back-- {
			if cache.held[ends[back].digest] {
				read = max(read, ends[back].length)
				break
			}
			if kind := prompt[back].Kind; kind != PieceTurn && (back == 0 || prompt[back-1].Kind != kind || kind != PieceCall && kind != PieceResult) {
				steps++
			}
		}
	}
	for index, piece := range prompt {
		if piece.marked && tokens(ends[index].length) >= cache.minimum {
			cache.held[ends[index].digest] = true
			kept = ends[index].length
		}
	}
	return read, kept
}

// endingCache is OpenAI's since GPT-5.6: it writes the prefix that ends with
// the last user message or group of tool results, and looks for one at the
// ends of the 20 before it and of the developer messages that open the
// conversation:
// https://developers.openai.com/api/docs/guides/prompt-caching#how-prefix-matching-works
type endingCache struct {
	held    map[[sha256.Size]byte]bool
	minimum int // in tokens
}

const endingLookback = 20

func (cache *endingCache) serve(prompt Prompt) (read, kept int) {
	ends := prefixesOf(prompt)
	last, seen := -1, 0
	for index := len(prompt) - 1; index >= 0; index-- {
		if !prompt[index].ends {
			continue
		}
		if last < 0 {
			last = index
		}
		opening := prompt[index].Kind == PieceSystem
		if seen++; (seen <= endingLookback+1 || opening) && cache.held[ends[index].digest] {
			read = max(read, ends[index].length)
		}
	}
	if last >= 0 && tokens(ends[last].length) >= cache.minimum {
		cache.held[ends[last].digest] = true
		kept = ends[last].length
	}
	return read, kept
}

// prefixCache is that of the providers that need no marks and look at no
// message ends: the longest beginning a prompt shares with an earlier one, in
// units of so many tokens. Gemini's implicit cache and vLLM's work so:
// https://ai.google.dev/gemini-api/docs/caching#implicit-caching and
// https://docs.vllm.ai/en/latest/design/prefix_caching.html
type prefixCache struct {
	held          []string
	minimum, unit int // in tokens
}

func (cache *prefixCache) serve(prompt Prompt) (read, kept int) {
	whole := prompt.Text()
	for _, held := range cache.held {
		shared := 0
		for shared < len(held) && shared < len(whole) && held[shared] == whole[shared] {
			shared++
		}
		read = max(read, cache.units(shared))
	}
	cache.held = append(cache.held, strings.Clone(whole))
	return read, cache.units(len(whole))
}

// units is how much of length the cache holds: whole units, past the minimum.
func (cache *prefixCache) units(length int) int {
	if tokens(length) < cache.minimum {
		return 0
	}
	size := cache.unit * 4
	return length / size * size
}
