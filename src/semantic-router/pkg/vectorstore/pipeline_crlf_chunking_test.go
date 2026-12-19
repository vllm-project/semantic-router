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
	"sort"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("IngestionPipeline auto chunking line endings", func() {
	var f *ingestionPipelineTestFixture

	BeforeEach(func() {
		f = newIngestionPipelineTestFixture()
	})

	AfterEach(func() {
		f.cleanup()
	})

	type lineEndingCase struct {
		filename string
		strategy *ChunkingStrategy
		content  string
		want     []string
	}

	ingest := func(tc lineEndingCase) {
		GinkgoHelper()

		vs := f.createStore("line-endings")
		record := f.saveFile(tc.filename, tc.content)

		vsf, err := f.pipeline.AttachFile(vs.ID, record.ID, tc.strategy)
		Expect(err).NotTo(HaveOccurred())
		expectPipelineStatus(f.pipeline, vsf.ID, "completed")

		stored, err := f.store.Read(record.ID)
		Expect(err).NotTo(HaveOccurred())
		Expect(string(stored)).To(Equal(tc.content))

		Expect(f.embedder.called).To(Equal(len(tc.want)))

		results, err := f.backend.Search(f.ctx, vs.ID, []float32{0.1, 0.1, 0.1}, 10, 0, nil)
		Expect(err).NotTo(HaveOccurred())
		sort.Slice(results, func(i, j int) bool {
			return results[i].ChunkIndex < results[j].ChunkIndex
		})

		got := make([]string, len(results))
		for i, result := range results {
			Expect(result.ChunkIndex).To(Equal(i))
			got[i] = result.Content
		}
		Expect(got).To(Equal(tc.want))
	}

	paragraphs := []string{"Alpha.", "Beta.", "Gamma."}
	auto := &ChunkingStrategy{Type: "auto"}

	DescribeTable("should split paragraphs on blank lines for LF and CRLF files",
		ingest,
		Entry("TXT, default strategy, LF", lineEndingCase{
			filename: "notes.txt",
			content:  "Alpha.\n\nBeta.\n\nGamma.",
			want:     paragraphs,
		}),
		Entry("TXT, default strategy, CRLF", lineEndingCase{
			filename: "notes.txt",
			content:  "Alpha.\r\n\r\nBeta.\r\n\r\nGamma.",
			want:     paragraphs,
		}),
		Entry("TXT, explicit auto, LF", lineEndingCase{
			filename: "notes.txt",
			strategy: auto,
			content:  "Alpha.\n\nBeta.\n\nGamma.",
			want:     paragraphs,
		}),
		Entry("TXT, explicit auto, CRLF", lineEndingCase{
			filename: "notes.txt",
			strategy: auto,
			content:  "Alpha.\r\n\r\nBeta.\r\n\r\nGamma.",
			want:     paragraphs,
		}),
		Entry("Markdown, default strategy, LF", lineEndingCase{
			filename: "notes.md",
			content:  "Alpha.\n\nBeta.\n\nGamma.",
			want:     paragraphs,
		}),
		Entry("Markdown, default strategy, CRLF", lineEndingCase{
			filename: "notes.md",
			content:  "Alpha.\r\n\r\nBeta.\r\n\r\nGamma.",
			want:     paragraphs,
		}),
		Entry("Markdown, explicit auto, LF", lineEndingCase{
			filename: "notes.md",
			strategy: auto,
			content:  "Alpha.\n\nBeta.\n\nGamma.",
			want:     paragraphs,
		}),
		Entry("Markdown, explicit auto, CRLF", lineEndingCase{
			filename: "notes.md",
			strategy: auto,
			content:  "Alpha.\r\n\r\nBeta.\r\n\r\nGamma.",
			want:     paragraphs,
		}),
		Entry("TXT, default strategy, lone CR", lineEndingCase{
			filename: "notes.txt",
			content:  "Alpha.\r\rBeta.\r\rGamma.",
			want:     paragraphs,
		}),
		Entry("Markdown, explicit auto, lone CR", lineEndingCase{
			filename: "notes.md",
			strategy: auto,
			content:  "Alpha.\r\rBeta.\r\rGamma.",
			want:     paragraphs,
		}),
	)

	DescribeTable("should keep lines separated by a single line break in one chunk",
		ingest,
		Entry("TXT, default strategy, LF", lineEndingCase{
			filename: "notes.txt",
			content:  "Alpha.\nBeta.\nGamma.",
			want:     []string{"Alpha.\nBeta.\nGamma."},
		}),
		Entry("TXT, default strategy, CRLF", lineEndingCase{
			filename: "notes.txt",
			content:  "Alpha.\r\nBeta.\r\nGamma.",
			want:     []string{"Alpha.\nBeta.\nGamma."},
		}),
		Entry("Markdown, explicit auto, LF", lineEndingCase{
			filename: "notes.md",
			strategy: auto,
			content:  "Alpha.\nBeta.\nGamma.",
			want:     []string{"Alpha.\nBeta.\nGamma."},
		}),
		Entry("Markdown, explicit auto, CRLF", lineEndingCase{
			filename: "notes.md",
			strategy: auto,
			content:  "Alpha.\r\nBeta.\r\nGamma.",
			want:     []string{"Alpha.\nBeta.\nGamma."},
		}),
		Entry("Markdown, explicit auto, lone CR", lineEndingCase{
			filename: "notes.md",
			strategy: auto,
			content:  "Alpha.\rBeta.\rGamma.",
			want:     []string{"Alpha.\nBeta.\nGamma."},
		}),
	)
})
