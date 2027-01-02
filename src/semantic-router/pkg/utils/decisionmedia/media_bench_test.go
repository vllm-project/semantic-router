package decisionmedia

import (
	"bytes"
	"encoding/base64"
	"testing"
)

// BenchmarkSelect validates a request's attachments: a screenshot, and the
// most images a deployment takes at their largest size.
func BenchmarkSelect(b *testing.B) {
	for _, media := range []struct {
		name         string
		count, bytes int
	}{{"1x1MB", 1, 1 << 20}, {"4x8MB", 4, ImageMaxBytes}} {
		data := bytes.Repeat([]byte{0x5a, 0xc3, 0x17, 0x88, 0xfe}, media.bytes/5+1)[:media.bytes]
		copy(data, "\x89PNG\r\n\x1a\n")
		url := "data:image/png;base64," + base64.StdEncoding.EncodeToString(data)
		b.Run(media.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(media.count * len(url)))
			for range b.N {
				sources := make([]*Source, media.count)
				for index := range sources {
					sources[index] = &Source{Kind: "image", URL: url}
				}
				if got := Select(sources, Policy{Images: &Limit{Count: 4, Bytes: ImageMaxBytes}}, nil); len(got.Images) != media.count {
					b.Fatal("an attachment was skipped")
				}
			}
		})
	}
}
