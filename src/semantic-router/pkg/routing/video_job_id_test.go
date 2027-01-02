package routing

import (
	"errors"
	"strings"
	"testing"
)

func TestVideoJobIDRoundTrip(t *testing.T) {
	for _, tc := range []struct {
		name, route, providerID, encoded string
	}{
		{"ordinary", "video-route", "video_123", "video-route:video_123"},
		{"same prefix collision", "video-route", "video-route:abc", "video-route:video-route:abc"},
		{"additional colons", "video-route", "opaque:abc:def", "video-route:opaque:abc:def"},
		{"leading colon", "video-route", ":abc", "video-route::abc"},
		{"model style route", "models/video", "job", "models/video:job"},
		{"provider path characters", "video-route", "a/%2F?b#c+d", "video-route:a/%2F?b#c+d"},
		{"provider whitespace preserved", "video-route", " a b ", "video-route: a b "},
		{"UTF-8 identity", "视频", "视频:作业", "视频:视频:作业"},
		{"exact byte limit", "r", strings.Repeat("x", maxVideoJobIDBytes-2), "r:" + strings.Repeat("x", maxVideoJobIDBytes-2)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			encoded, err := EncodeVideoJobID(tc.route, tc.providerID)
			if err != nil || encoded != tc.encoded {
				t.Fatalf("EncodeVideoJobID = %q, %v; want %q", encoded, err, tc.encoded)
			}
			route, providerID, err := DecodeVideoJobID(encoded)
			if err != nil || route != tc.route || providerID != tc.providerID {
				t.Fatalf("DecodeVideoJobID = %q, %q, %v; want %q, %q", route, providerID, err, tc.route, tc.providerID)
			}
		})
	}
}

func TestVideoJobIDNestedRouter(t *testing.T) {
	raw := "video-route:job"
	inner, err := EncodeVideoJobID("video-route", raw)
	if err != nil {
		t.Fatal(err)
	}
	outer, err := EncodeVideoJobID("outer", inner)
	if err != nil {
		t.Fatal(err)
	}
	route, next, err := DecodeVideoJobID(outer)
	if err != nil || route != "outer" || next != inner {
		t.Fatalf("outer decoded = %q, %q, %v; want outer, %q", route, next, err, inner)
	}
	route, next, err = DecodeVideoJobID(next)
	if err != nil || route != "video-route" || next != raw {
		t.Fatalf("inner decoded = %q, %q, %v; want video-route, %q", route, next, err, raw)
	}
}

func TestEncodeVideoJobIDRejectsInvalidParts(t *testing.T) {
	for _, tc := range []struct {
		name, route, providerID string
	}{
		{"no route", "", "job"},
		{"route whitespace", " route ", "job"},
		{"ambiguous route", "route:inner", "job"},
		{"no provider ID", "route", ""},
		{"blank provider ID", "route", "  "},
		{"route control", "route\rname", "job"},
		{"provider control", "route", "job\x00id"},
		{"route invalid UTF-8", "\xff", "job"},
		{"provider invalid UTF-8", "route", "\xff"},
		{"oversized route", strings.Repeat("r", maxVideoJobIDBytes), "job"},
		{"oversized combined ID", "r", strings.Repeat("x", maxVideoJobIDBytes-1)},
		{"UTF-8 exceeds byte limit", "r", strings.Repeat("猫", maxVideoJobIDBytes/3+1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			id, err := EncodeVideoJobID(tc.route, tc.providerID)
			if !errors.Is(err, ErrInvalidVideoJobID) || id != "" {
				t.Fatalf("EncodeVideoJobID = %q, %v; want empty ID, ErrInvalidVideoJobID", id, err)
			}
		})
	}
}

func TestDecodeVideoJobIDRejectsMalformed(t *testing.T) {
	for _, tc := range []struct {
		name, id string
	}{
		{"empty", ""},
		{"missing separator", "job"},
		{"empty route", ":job"},
		{"empty provider ID", "route:"},
		{"route whitespace", " route:job"},
		{"blank provider ID", "route:   "},
		{"route control", "route\tname:job"},
		{"provider control", "route:job\r\n"},
		{"invalid UTF-8", "route:\xff"},
		{"oversized", "r:" + strings.Repeat("x", maxVideoJobIDBytes-1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			route, providerID, err := DecodeVideoJobID(tc.id)
			if !errors.Is(err, ErrInvalidVideoJobID) || route != "" || providerID != "" {
				t.Fatalf("DecodeVideoJobID = %q, %q, %v; want zero parts, ErrInvalidVideoJobID", route, providerID, err)
			}
		})
	}
}
