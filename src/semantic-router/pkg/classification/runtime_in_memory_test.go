package classification

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

// memoryListener accepts the connections that dials open to its address. They
// are pipes in memory, so a test in a synctest bubble can serve a runtime: a
// goroutine that waits for a pipe lets the bubble's time go on, and one that
// waits for the network does not.
type memoryListener struct {
	address string
	conns   chan net.Conn
	closed  chan struct{}
	once    sync.Once
}

// memoryDomain ends the address of every memoryListener.
const memoryDomain = ".memory.test:80"

var (
	memoryListeners sync.Map // by address, until closed
	memoryAddresses atomic.Int64
)

func init() {
	dial := modelservice.DialRuntime
	modelservice.DialRuntime = func(ctx context.Context, network, address string) (net.Conn, error) {
		if listener, ok := memoryListeners.Load(address); ok {
			return listener.(*memoryListener).dial(ctx)
		}
		if strings.HasSuffix(address, memoryDomain) {
			// A dial after Close: refuse it, as a name lookup would leave the bubble.
			return nil, net.ErrClosed
		}
		return dial(ctx, network, address)
	}
}

func (l *memoryListener) dial(ctx context.Context) (net.Conn, error) {
	client, server := net.Pipe()
	select {
	case l.conns <- server:
		return client, nil
	case <-l.closed:
		return nil, net.ErrClosed
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (l *memoryListener) Accept() (net.Conn, error) {
	select {
	case conn := <-l.conns:
		return conn, nil
	case <-l.closed:
		return nil, net.ErrClosed
	}
}

func (l *memoryListener) Close() error {
	l.once.Do(func() {
		memoryListeners.Delete(l.address)
		close(l.closed)
	})
	return nil
}

func (l *memoryListener) Addr() net.Addr { return &net.UnixAddr{Name: l.address, Net: "memory"} }

// serveInMemory serves handler at the URL it returns until the test ends, which
// has to run in a synctest bubble.
func serveInMemory(t *testing.T, handler http.Handler) string {
	t.Helper()
	listener := &memoryListener{address: fmt.Sprintf("runtime-%d%s", memoryAddresses.Add(1), memoryDomain), conns: make(chan net.Conn), closed: make(chan struct{})}
	memoryListeners.Store(listener.address, listener)
	server := &http.Server{Handler: handler} // #nosec G112 -- a test's own client in memory
	go func() { _ = server.Serve(listener) }()
	t.Cleanup(func() {
		_ = server.Close()
		time.Sleep(time.Second) // net/http lets a connection that it closes rest for 500 ms
	})
	return "http://" + listener.address[:len(listener.address)-len(":80")]
}
