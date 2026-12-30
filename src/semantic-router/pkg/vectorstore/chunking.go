/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package vectorstore

import (
	"strings"
	"unicode/utf8"
)

// Default chunking parameters (character-based approximation of tokens).
const (
	DefaultMaxChunkSize = 800
	DefaultChunkOverlap = 400
)

// ChunkText splits text into chunks according to the given strategy.
// If strategy is nil, "auto" strategy is used.
func ChunkText(text string, strategy *ChunkingStrategy) []TextChunk {
	var chunks []TextChunk
	_ = forEachChunk(text, strategy, func(chunk TextChunk) error {
		chunks = append(chunks, chunk)
		return nil
	})
	return chunks
}

func forEachChunk(text string, strategy *ChunkingStrategy, yield func(TextChunk) error) error {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	idx := 0
	if chunkingStrategyType(strategy) == "static" {
		maxSize, overlap := staticChunkConfig(strategy)
		return forEachStaticChunk(text, maxSize, overlap, &idx, yield)
	}
	return forEachAutoChunk(text, &idx, yield)
}

func chunkingStrategyType(strategy *ChunkingStrategy) string {
	if strategy == nil || strategy.Type == "" || strategy.Type == "auto" {
		return "auto"
	}
	if strategy.Type == "static" {
		return "static"
	}
	return "auto"
}

func staticChunkConfig(strategy *ChunkingStrategy) (int, int) {
	maxSize := DefaultMaxChunkSize
	overlap := DefaultChunkOverlap

	if strategy.Static == nil {
		return maxSize, overlap
	}
	if strategy.Static.MaxChunkSizeTokens > 0 {
		maxSize = strategy.Static.MaxChunkSizeTokens
	}
	requestedOverlap := strategy.Static.ChunkOverlapTokens
	if requestedOverlap > 0 || (requestedOverlap == 0 && strategy.Static.overlapExplicit) {
		overlap = requestedOverlap
	}
	return maxSize, overlap
}

func forEachAutoChunk(text string, idx *int, yield func(TextChunk) error) error {
	for remaining := text; ; {
		paragraph := remaining
		next := ""
		hasNext := false
		if pos := strings.Index(remaining, "\n\n"); pos >= 0 {
			paragraph = remaining[:pos]
			next = remaining[pos+2:]
			hasNext = true
		}
		paragraph = strings.TrimSpace(paragraph)
		if paragraph != "" {
			if err := forEachHeadingPart(paragraph, func(part string) error {
				part = strings.TrimSpace(part)
				if part == "" {
					return nil
				}
				return forEachStaticChunk(part, DefaultMaxChunkSize, DefaultChunkOverlap, idx, yield)
			}); err != nil {
				return err
			}
		}
		if !hasNext {
			return nil
		}
		remaining = next
	}
}

func forEachHeadingPart(block string, yield func(string) error) error {
	partStart := 0
	lineStart := 0
	hasLine := false
	for lineStart <= len(block) {
		lineEnd := len(block)
		if rel := strings.IndexByte(block[lineStart:], '\n'); rel >= 0 {
			lineEnd = lineStart + rel
		}
		line := block[lineStart:lineEnd]
		if strings.HasPrefix(strings.TrimSpace(line), "#") && hasLine {
			if err := yield(block[partStart : lineStart-1]); err != nil {
				return err
			}
			partStart = lineStart
		}
		hasLine = true
		if lineEnd == len(block) {
			break
		}
		lineStart = lineEnd + 1
	}
	if hasLine {
		return yield(block[partStart:])
	}
	return nil
}

func forEachStaticChunk(text string, maxSize, overlap int, idx *int, yield func(TextChunk) error) error {
	if maxSize <= 0 {
		maxSize = DefaultMaxChunkSize
	}
	if overlap < 0 {
		overlap = 0
	}
	if overlap >= maxSize {
		overlap = maxSize / 2
	}
	if len(text) == 0 {
		return nil
	}

	step := maxSize - overlap
	if step <= 0 {
		step = 1
	}

	start := 0
	end := advanceRunes(text, 0, maxSize)
	for start < len(text) {
		chunk := strings.TrimSpace(text[start:end])
		if chunk != "" {
			if err := yield(TextChunk{
				Content:    strings.ToValidUTF8(chunk, "\uFFFD"),
				ChunkIndex: *idx,
			}); err != nil {
				return err
			}
			(*idx)++
		}
		if end == len(text) {
			break
		}
		start = advanceRunes(text, start, step)
		end = advanceRunes(text, end, step)
	}
	return nil
}

func advanceRunes(text string, pos, count int) int {
	for i := 0; i < count && pos < len(text); i++ {
		if text[pos] < utf8.RuneSelf {
			pos++
			continue
		}
		_, size := utf8.DecodeRuneInString(text[pos:])
		pos += size
	}
	return pos
}
