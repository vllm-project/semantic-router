package proxy

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestReverseProxyAppendsClientIPToXForwardedForOnce(t *testing.T) {
	var got []string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Values("X-Forwarded-For")
	}))
	defer upstream.Close()

	p, err := NewReverseProxy(upstream.URL, "/embedded/prometheus", false)
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name  string
		prior string
		want  string
	}{
		{name: "direct client", want: "203.0.113.7"},
		{name: "behind another proxy", prior: "198.51.100.1", want: "198.51.100.1, 203.0.113.7"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got = nil
			req := httptest.NewRequest(http.MethodGet, "/embedded/prometheus/api/v1/query", nil)
			req.RemoteAddr = "203.0.113.7:51234"
			if tc.prior != "" {
				req.Header.Set("X-Forwarded-For", tc.prior)
			}
			p.ServeHTTP(httptest.NewRecorder(), req)
			if len(got) != 1 || got[0] != tc.want {
				t.Fatalf("X-Forwarded-For = %q, want %q", got, tc.want)
			}
		})
	}
}
