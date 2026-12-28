package gateway

import (
	"bufio"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"encoding/pem"
	"io"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"golang.org/x/net/http2"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

func serveForTest(t *testing.T, handler http.Handler, opts ServerOptions) (string, func()) {
	t.Helper()
	ln, err := Listen("127.0.0.1:0", opts)
	if err != nil {
		t.Fatal(err)
	}
	server := NewServer(handler, opts)
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = Serve(server, ln)
	}()
	return ln.Addr().String(), func() {
		_ = server.Close()
		<-done
	}
}

func protoHandler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, r.Proto)
	})
}

func get(t *testing.T, client *http.Client, url string) string {
	t.Helper()
	resp, err := client.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return string(body)
}

// writeCertificate writes a self-signed certificate for 127.0.0.1 and its key.
func writeCertificate(t *testing.T) (certFile, keyFile string, pool *x509.CertPool) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	template := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "gateway-test"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
	}
	der, err := x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	certFile, keyFile = filepath.Join(dir, "tls.crt"), filepath.Join(dir, "tls.key")
	if err = os.WriteFile(certFile, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(keyFile, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER}), 0o600); err != nil {
		t.Fatal(err)
	}
	leaf, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	pool = x509.NewCertPool()
	pool.AddCert(leaf)
	return certFile, keyFile, pool
}

func TestServerSpeaksHTTP1AndH2C(t *testing.T) {
	addr, stop := serveForTest(t, protoHandler(), ServerOptions{})
	defer stop()

	if got := get(t, &http.Client{}, "http://"+addr); got != "HTTP/1.1" {
		t.Fatalf("HTTP/1.1 client got %q", got)
	}
	h2c := &http.Client{Transport: &http2.Transport{
		AllowHTTP: true,
		DialTLS: func(network, addr string, _ *tls.Config) (net.Conn, error) {
			return net.Dial(network, addr)
		},
	}}
	if got := get(t, h2c, "http://"+addr); got != "HTTP/2.0" {
		t.Fatalf("h2c client got %q", got)
	}
}

type pinFunc func() (Serving, func(), error)

func (f pinFunc) Pin(context.Context, string) (Serving, func(), error) { return f() }

// slowUpstream answers after 400 ms unless the call is canceled first.
type slowUpstream struct{}

func (slowUpstream) Execute(ctx context.Context, _ *routing.Call, _ string) (*upstream.Result, error) {
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-time.After(400 * time.Millisecond):
		return &upstream.Result{Response: okUpstream("{}", http.Header{"Content-Type": {"application/json"}})()}, nil
	}
}

// A listener's timeout bounds a whole call, so it bounds a stalled request
// body too: the gateway answers instead of holding the connection, and the
// configuration generation the request pinned, forever.
func TestServerTimesOutAStalledRequestBody(t *testing.T) {
	released := make(chan struct{}, 1)
	handler, newErr := NewHandler(Options{
		Serving: pinFunc(func() (Serving, func(), error) {
			serving := Serving{Engine: routing.NewEngine(&fakeProcessor{}, routing.DefaultOptions), Upstream: slowUpstream{}}
			return serving, func() { released <- struct{}{} }, nil
		}),
		Listener:    "http-8899",
		ReadTimeout: 200 * time.Millisecond,
	})
	if newErr != nil {
		t.Fatal(newErr)
	}
	addr, stop := serveForTest(t, handler, ServerOptions{IdleTimeout: 200 * time.Millisecond})
	defer stop()
	const head = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\n\r\n{\"model\":"
	http1 := func() (int, error) {
		conn, err := net.Dial("tcp", addr)
		if err != nil {
			return 0, err
		}
		defer func() { _ = conn.Close() }()
		if _, err = io.WriteString(conn, head); err != nil {
			return 0, err
		}
		resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
		if err != nil {
			return 0, err
		}
		return resp.StatusCode, resp.Body.Close()
	}
	h2c := func() (int, error) {
		body, stall := io.Pipe()
		defer func() { _ = stall.Close() }()
		go func() { _, _ = stall.Write([]byte(`{"model":`)) }()
		req, err := http.NewRequest(http.MethodPost, "http://"+addr+"/v1/chat/completions", body)
		if err != nil {
			return 0, err
		}
		req.ContentLength = 100
		resp, err := (&http.Client{Transport: &http2.Transport{AllowHTTP: true, DialTLSContext: func(ctx context.Context, network, addr string, _ *tls.Config) (net.Conn, error) {
			return (&net.Dialer{}).DialContext(ctx, network, addr)
		}}}).Do(req)
		if err != nil {
			return 0, err
		}
		return resp.StatusCode, resp.Body.Close()
	}
	for name, send := range map[string]func() (int, error){"HTTP/1.1": http1, "h2c": h2c} {
		answered := make(chan int, 1)
		go func() {
			status, err := send()
			if err != nil {
				t.Errorf("%s: %v", name, err)
			}
			answered <- status
		}()
		select {
		case status := <-answered:
			if status != http.StatusRequestTimeout {
				t.Fatalf("%s: stalled body answered %d, want 408", name, status)
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("%s: a stalled body held the connection past the listener timeout", name)
		}
		select {
		case <-released:
		case <-time.After(5 * time.Second):
			t.Fatalf("%s: the request kept its configuration generation", name)
		}
	}
	// The deadline ends with the body: an answer slower than the timeout
	// still arrives.
	resp, err := http.Post("http://"+addr+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"m"}`))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	<-released
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("a complete request with a slow answer got %d", resp.StatusCode)
	}
}

func TestServerServesTLSWithALPN(t *testing.T) {
	certFile, keyFile, pool := writeCertificate(t)
	tlsConfig, err := LoadTLS(certFile, keyFile, nil)
	if err != nil {
		t.Fatal(err)
	}
	addr, stop := serveForTest(t, protoHandler(), ServerOptions{TLS: tlsConfig})
	defer stop()

	h2 := &http.Client{Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: pool}, ForceAttemptHTTP2: true}}
	if got := get(t, h2, "https://"+addr); got != "HTTP/2.0" {
		t.Fatalf("an HTTP/2 client over TLS got %q", got)
	}
	h1 := &http.Client{Transport: &http.Transport{
		TLSClientConfig: &tls.Config{RootCAs: pool},
		TLSNextProto:    map[string]func(string, *tls.Conn) http.RoundTripper{},
	}}
	if got := get(t, h1, "https://"+addr); got != "HTTP/1.1" {
		t.Fatalf("an HTTP/1.1 client over TLS got %q", got)
	}
	if resp, err := (&http.Client{}).Get("http://" + addr); err == nil {
		resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("a cleartext request to a TLS listener got %d", resp.StatusCode)
		}
	}
	old := &tls.Config{RootCAs: pool, MaxVersion: tls.VersionTLS11}
	if resp, err := (&http.Client{Transport: &http.Transport{TLSClientConfig: old}}).Get("https://" + addr); err == nil {
		resp.Body.Close()
		t.Fatal("TLS 1.1 must be refused, as Envoy refuses it")
	}
}

func TestLoadTLSRejectsAMismatchedKey(t *testing.T) {
	certFile, _, _ := writeCertificate(t)
	_, otherKey, _ := writeCertificate(t)
	if _, err := LoadTLS(certFile, otherKey, nil); err == nil {
		t.Fatal("a key that does not match the certificate must be rejected")
	}
	if _, err := LoadTLS(filepath.Join(t.TempDir(), "missing.crt"), otherKey, nil); err == nil {
		t.Fatal("a missing certificate must be rejected")
	}
}

func TestListenBoundsConcurrentConnections(t *testing.T) {
	addr, stop := serveForTest(t, protoHandler(), ServerOptions{MaxConnections: 1})
	defer stop()

	first, err := net.Dial("tcp", addr)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = io.WriteString(first, "GET / HTTP/1.1\r\nHost: x\r\n\r\n"); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 64)
	if _, err = first.Read(buf); err != nil {
		t.Fatalf("the first connection must be served: %v", err)
	}

	second, err := net.Dial("tcp", addr)
	if err != nil {
		t.Fatal(err)
	}
	defer second.Close()
	if _, err := io.WriteString(second, "GET / HTTP/1.1\r\nHost: x\r\n\r\n"); err != nil {
		t.Fatal(err)
	}
	_ = second.SetReadDeadline(time.Now().Add(200 * time.Millisecond))
	if _, err := second.Read(buf); err == nil {
		t.Fatal("a connection over the limit must wait for a free slot")
	}

	_ = first.Close()
	_ = second.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := second.Read(buf); err != nil {
		t.Fatalf("the waiting connection must be served once a slot frees: %v", err)
	}
}

type rawResponse struct {
	proto  string
	status int
	close  bool
	body   string
}

func sendRawRequest(t *testing.T, addr, raw string) rawResponse {
	t.Helper()
	conn, err := net.DialTimeout("tcp", addr, 2*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = conn.Close() }()
	_ = conn.SetDeadline(time.Now().Add(5 * time.Second))
	if _, err = io.WriteString(conn, raw); err != nil {
		t.Fatal(err)
	}
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return rawResponse{
		proto:  resp.Proto,
		status: resp.StatusCode,
		close:  resp.Close,
		body:   string(body),
	}
}

func TestServerFallsBackToHTTP1ForH2CUpgrade(t *testing.T) {
	const upgradeHeaders = "Connection: Upgrade, HTTP2-Settings\r\nUpgrade: h2c\r\nHTTP2-Settings: AAMAAABkAAQAAP__\r\n"

	t.Run("GET and POST preserve method, proto, and body", func(t *testing.T) {
		addr, stop := serveForTest(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, err := io.ReadAll(r.Body)
			if err != nil {
				t.Errorf("read body: %v", err)
				return
			}
			_, _ = io.WriteString(w, r.Proto+" "+r.Method+" "+string(body))
		}), ServerOptions{})
		defer stop()

		res := sendRawRequest(t, addr, "GET / HTTP/1.1\r\nHost: localhost\r\n"+upgradeHeaders+"\r\n")
		if res.status != http.StatusOK || res.proto != "HTTP/1.1" || res.body != "HTTP/1.1 GET " {
			t.Fatalf("GET upgrade fallback = %s %d %q", res.proto, res.status, res.body)
		}

		const payload = `{"model":"m","input":"hello"}`
		postReq := "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n" +
			upgradeHeaders +
			"Content-Type: application/json\r\n" +
			"Content-Length: 29\r\n\r\n" + payload
		res = sendRawRequest(t, addr, postReq)
		if res.status != http.StatusOK || res.proto != "HTTP/1.1" || res.body != "HTTP/1.1 POST "+payload {
			t.Fatalf("POST upgrade fallback = %s %d %q", res.proto, res.status, res.body)
		}
	})

	t.Run("enforces listener api_keys over HTTP/1.1 fallback", func(t *testing.T) {
		p := &fakeProcessor{}
		u := &fakeUpstream{resp: okUpstream(`{"ok":true}`, http.Header{"Content-Type": {"application/json"}})}
		addr, stop := serveForTest(t, newTestHandler(t, p, u, "secret-key"), ServerOptions{})
		defer stop()

		unauthReq := "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n" +
			upgradeHeaders + "Content-Length: 13\r\n\r\n" + `{"model":"m"}`
		res := sendRawRequest(t, addr, unauthReq)
		if res.status != http.StatusUnauthorized || res.proto != "HTTP/1.1" {
			t.Fatalf("unauthenticated upgrade = %s %d, want HTTP/1.1 401", res.proto, res.status)
		}

		authReq := "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n" +
			upgradeHeaders + "Authorization: Bearer secret-key\r\nContent-Length: 13\r\n\r\n" + `{"model":"m"}`
		res = sendRawRequest(t, addr, authReq)
		if res.status != http.StatusOK || res.proto != "HTTP/1.1" || res.body != `{"ok":true}` {
			t.Fatalf("authenticated upgrade = %s %d %q", res.proto, res.status, res.body)
		}
	})

	t.Run("rejects oversized body early without buffering", func(t *testing.T) {
		for _, tc := range []struct {
			name  string
			extra string
		}{
			{name: "plain HTTP/1.1", extra: ""},
			{name: "Upgrade: h2c", extra: upgradeHeaders},
		} {
			t.Run(tc.name, func(t *testing.T) {
				p := &fakeProcessor{}
				u := &fakeUpstream{resp: okUpstream("unused", http.Header{})}
				h, err := NewHandler(Options{
					Serving:             Static(Serving{Engine: routing.NewEngine(p, routing.DefaultOptions), Upstream: u}),
					MaxRequestBodyBytes: 8,
				})
				if err != nil {
					t.Fatal(err)
				}
				addr, stop := serveForTest(t, h, ServerOptions{})
				defer stop()

				req := "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n" +
					tc.extra + "Content-Length: 524288001\r\n\r\n{"
				res := sendRawRequest(t, addr, req)
				if res.status != http.StatusRequestEntityTooLarge || res.proto != "HTTP/1.1" || !res.close {
					t.Fatalf("oversized response = %s %d close=%t, want HTTP/1.1 413 close=true", res.proto, res.status, res.close)
				}
				var payload struct {
					Error struct {
						Code string `json:"code"`
					} `json:"error"`
				}
				if err := json.Unmarshal([]byte(res.body), &payload); err != nil || payload.Error.Code != "request_too_large" {
					t.Fatalf("oversized body = %q, err = %v", res.body, err)
				}
			})
		}
	})

	t.Run("stalled body times out and slow response after body succeeds", func(t *testing.T) {
		h, err := NewHandler(Options{
			Serving: pinFunc(func() (Serving, func(), error) {
				return Serving{Engine: routing.NewEngine(&fakeProcessor{}, routing.DefaultOptions), Upstream: slowUpstream{}}, func() {}, nil
			}),
			Listener:    "http-8899",
			ReadTimeout: 200 * time.Millisecond,
		})
		if err != nil {
			t.Fatal(err)
		}
		addr, stop := serveForTest(t, h, ServerOptions{IdleTimeout: 200 * time.Millisecond})
		defer stop()

		stalledReq := "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n" +
			upgradeHeaders + "Content-Length: 100\r\n\r\n{\"model\":"
		res := sendRawRequest(t, addr, stalledReq)
		if res.status != http.StatusRequestTimeout || res.proto != "HTTP/1.1" || !res.close || !strings.Contains(res.body, `"request_timeout"`) {
			t.Fatalf("stalled body = %s %d close=%t %q, want HTTP/1.1 408 request_timeout", res.proto, res.status, res.close, res.body)
		}

		validReq := "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n" +
			upgradeHeaders + "Content-Length: 13\r\n\r\n" + `{"model":"m"}`
		res = sendRawRequest(t, addr, validReq)
		if res.status != http.StatusOK || res.proto != "HTTP/1.1" || res.body != "{}" {
			t.Fatalf("slow response after body = %s %d %q, want HTTP/1.1 200 {}", res.proto, res.status, res.body)
		}
	})
}
