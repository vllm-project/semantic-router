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

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("JSON ingestion", func() {
	It("preserves integer identifiers in completed chunks", func() {
		f := newIngestionPipelineTestFixture()
		DeferCleanup(f.cleanup)

		store := f.createStore("orders")
		file := f.saveFile("orders.json",
			`{"order_id":9007199254740993,"ticket":12345678901234567890}`)

		attachment, err := f.pipeline.AttachFile(store.ID, file.ID, nil)
		Expect(err).NotTo(HaveOccurred())
		expectPipelineStatus(f.pipeline, attachment.ID, "completed")

		chunks, _, err := f.backend.ListChunks(f.ctx, store.ID, 10, nil)
		Expect(err).NotTo(HaveOccurred())
		Expect(chunks).To(HaveLen(1))
		Expect(chunks[0].FileID).To(Equal(file.ID))

		var identifiers map[string]uint64
		Expect(json.Unmarshal([]byte(chunks[0].Content), &identifiers)).To(Succeed())
		Expect(identifiers).To(Equal(map[string]uint64{
			"order_id": 9007199254740993,
			"ticket":   12345678901234567890,
		}))
	})
})
