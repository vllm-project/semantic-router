package protocolcodec

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
)

func benchmarkSSEChatFrame(size int) []byte {
	return []byte(`data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"` +
		strings.Repeat("x", size) +
		`"},"finish_reason":null}]}` + "\n\n")
}

func benchmarkSSEFramerChunks(b *testing.B, frame []byte, chunkSize int) {
	b.Helper()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		framer := newSSEFramer(len(frame))
		for offset := 0; offset < len(frame); offset += chunkSize {
			end := min(offset+chunkSize, len(frame))
			if _, err := framer.Push(frame[offset:end]); err != nil {
				b.Fatal(err)
			}
		}
	}
}

func BenchmarkSSEFramerLargeEvent(b *testing.B) {
	for _, size := range []int{64 << 10, 128 << 10, 256 << 10} {
		frame := benchmarkSSEChatFrame(size)
		for _, chunkSize := range []int{len(frame), 256} {
			b.Run(fmt.Sprintf("%dKiB/chunk=%d", size>>10, chunkSize), func(b *testing.B) {
				benchmarkSSEFramerChunks(b, frame, chunkSize)
			})
		}
	}
}

func BenchmarkSSEFramerCoalescedEvents(b *testing.B) {
	frame := benchmarkSSEChatFrame(8)
	for _, count := range []int{128, 512, 2048} {
		body := bytes.Repeat(frame, count)
		b.Run(fmt.Sprintf("frames=%d", count), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				framer := newSSEFramer(len(body))
				frames, err := framer.Push(body)
				if err != nil || len(frames) != count {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkSSEFramerTokenEvents(b *testing.B) {
	frame := benchmarkSSEChatFrame(8)
	body := bytes.Repeat(frame, 512)
	b.Run("frames=512/chunk=frame", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			framer := newSSEFramer(len(frame))
			frames := 0
			for offset := 0; offset < len(body); offset += len(frame) {
				pushed, err := framer.Push(body[offset : offset+len(frame)])
				if err != nil {
					b.Fatal(err)
				}
				frames += len(pushed)
			}
			if frames != 512 {
				b.Fatalf("frames = %d", frames)
			}
		}
	})
}
