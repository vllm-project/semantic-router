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
	"encoding/json"
	"slices"
	"strings"
	"unicode/utf8"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

// overlapFixtureText is the 2,400-character fixture from the issue: six
// contiguous 400-rune blocks so windows can be identified by their content.
func overlapFixtureText() string {
	return strings.Repeat("甲", 400) + strings.Repeat("乙", 400) +
		strings.Repeat("丙", 400) + strings.Repeat("丁", 400) +
		strings.Repeat("戊", 400) + strings.Repeat("己", 400)
}

// staticWindowContents mirrors chunkStatic's window math for an untrimmed
// ASCII/CJK fixture, including the stop-at-end rule that drops no extra
// trailing window once a chunk reaches the end of the text.
func staticWindowContents(text string, maxSize, overlap int) []string {
	runes := []rune(text)
	step := maxSize - overlap
	if step <= 0 {
		step = 1
	}
	var windows []string
	for start := 0; start < len(runes); start += step {
		end := start + maxSize
		if end > len(runes) {
			end = len(runes)
		}
		windows = append(windows, string(runes[start:end]))
		if end == len(runes) {
			break
		}
	}
	return windows
}

func chunkContentLengths(chunks []TextChunk) []int {
	lengths := make([]int, 0, len(chunks))
	for _, chunk := range chunks {
		lengths = append(lengths, utf8.RuneCountInString(chunk.Content))
	}
	return lengths
}

var _ = Describe("StaticChunkConfig overlap decoding", func() {
	DescribeTable("resolves an omitted, zero, and positive overlap",
		func(staticJSON string, wantOverlap int, wantLengths []int) {
			var strategy ChunkingStrategy
			Expect(json.Unmarshal([]byte(staticJSON), &strategy)).To(Succeed())
			Expect(strategy.Static).NotTo(BeNil())
			Expect(strategy.Static.ChunkOverlapTokens).To(Equal(wantOverlap))

			text := overlapFixtureText()
			chunks := ChunkText(text, &strategy)
			Expect(chunkContentLengths(chunks)).To(Equal(wantLengths))

			contents := make([]string, 0, len(chunks))
			for _, chunk := range chunks {
				contents = append(contents, chunk.Content)
			}
			Expect(contents).To(Equal(staticWindowContents(text, 800, wantOverlap)))
		},
		Entry("omitted overlap keeps the default", `{"type":"static","static":{"max_chunk_size_tokens":800}}`,
			400, []int{800, 800, 800, 800, 800}),
		Entry("explicit zero overlap produces disjoint windows",
			`{"type":"static","static":{"max_chunk_size_tokens":800,"chunk_overlap_tokens":0}}`,
			0, []int{800, 800, 800}),
		Entry("explicit positive overlap is honored",
			`{"type":"static","static":{"max_chunk_size_tokens":800,"chunk_overlap_tokens":200}}`,
			200, []int{800, 800, 800, 600}),
	)

	It("keeps the default for a Go-constructed config that omits overlap", func() {
		strategy := &ChunkingStrategy{
			Type:   "static",
			Static: &StaticChunkConfig{MaxChunkSizeTokens: 800},
		}

		chunks := ChunkText(overlapFixtureText(), strategy)
		Expect(chunkContentLengths(chunks)).To(Equal([]int{800, 800, 800, 800, 800}))
	})

	It("falls back to the default for an explicit negative overlap", func() {
		var strategy ChunkingStrategy
		Expect(json.Unmarshal([]byte(
			`{"type":"static","static":{"max_chunk_size_tokens":800,"chunk_overlap_tokens":-1}}`,
		), &strategy)).To(Succeed())
		Expect(strategy.Static.ChunkOverlapTokens).To(Equal(-1))

		text := overlapFixtureText()
		chunks := ChunkText(text, &strategy)
		Expect(chunkContentLengths(chunks)).To(Equal([]int{800, 800, 800, 800, 800}))

		contents := make([]string, 0, len(chunks))
		for _, chunk := range chunks {
			contents = append(contents, chunk.Content)
		}
		Expect(contents).To(Equal(staticWindowContents(text, 800, DefaultChunkOverlap)))
	})
})

var _ = Describe("Static overlap during file ingestion", func() {
	DescribeTable("stores the requested windows",
		func(staticJSON string, wantOverlap int, wantLengths []int) {
			f := newIngestionPipelineTestFixture()
			DeferCleanup(f.cleanup)

			text := overlapFixtureText()
			vs := f.createStore("explicit-overlap")
			record := f.saveFile("overlap.txt", text)

			var strategy ChunkingStrategy
			Expect(json.Unmarshal([]byte(staticJSON), &strategy)).To(Succeed())
			file, err := f.pipeline.AttachFile(vs.ID, record.ID, &strategy)
			Expect(err).NotTo(HaveOccurred())
			expectPipelineStatus(f.pipeline, file.ID, "completed")

			results, err := f.backend.Search(f.ctx, vs.ID, []float32{0.1, 0.1, 0.1}, 16, 0, nil)
			Expect(err).NotTo(HaveOccurred())
			slices.SortFunc(results, func(a, b SearchResult) int { return a.ChunkIndex - b.ChunkIndex })

			lengths := make([]int, 0, len(results))
			for _, chunk := range results {
				lengths = append(lengths, utf8.RuneCountInString(chunk.Content))
			}
			Expect(lengths).To(Equal(wantLengths))
			Expect(f.embedder.called).To(Equal(len(wantLengths)))

			status, err := f.pipeline.GetFileStatus(file.ID)
			Expect(err).NotTo(HaveOccurred())
			Expect(status.ChunkingStrategy.Static.ChunkOverlapTokens).To(Equal(wantOverlap))

			if wantOverlap == 0 {
				// Explicit zero must store three disjoint 800-character windows.
				runes := []rune(text)
				Expect(results[0].Content).To(Equal(string(runes[0:800])))
				Expect(results[1].Content).To(Equal(string(runes[800:1600])))
				Expect(results[2].Content).To(Equal(string(runes[1600:2400])))
			}
		},
		Entry("omitted overlap keeps the default", `{"type":"static","static":{"max_chunk_size_tokens":800}}`,
			400, []int{800, 800, 800, 800, 800}),
		Entry("explicit zero overlap produces disjoint windows",
			`{"type":"static","static":{"max_chunk_size_tokens":800,"chunk_overlap_tokens":0}}`,
			0, []int{800, 800, 800}),
		Entry("explicit positive overlap is honored",
			`{"type":"static","static":{"max_chunk_size_tokens":800,"chunk_overlap_tokens":200}}`,
			200, []int{800, 800, 800, 600}),
		Entry("explicit negative overlap falls back to the default",
			`{"type":"static","static":{"max_chunk_size_tokens":800,"chunk_overlap_tokens":-1}}`,
			-1, []int{800, 800, 800, 800, 800}),
	)
})
