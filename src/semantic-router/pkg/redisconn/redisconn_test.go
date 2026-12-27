package redisconn

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"net"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/alicebob/miniredis/v2/server"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
)

func TestOneServerWithAPasswordFromTheEnvironment(t *testing.T) {
	server := miniredis.RunT(t)
	server.RequireUserAuth("router", "s3cret")
	t.Setenv("ROUTER_REDIS_PASSWORD", "s3cret")
	client, err := NewClient(&config.RedisConnectionConfig{
		Address: server.Addr(), Username: "router", PasswordEnv: "ROUTER_REDIS_PASSWORD", Database: 2,
	}, Options{Timeout: time.Second})
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	require.NoError(t, client.Set(t.Context(), "k", "v", 0).Err())
	server.Select(2)
	require.Equal(t, "v", mustGet(t, server, "k"))
}

// A named password variable that is unset fails at startup instead of
// connecting unauthenticated; a connection that names nothing, or both a
// server and Sentinels, is refused.
func TestAConnectionThatCannotBeTrustedIsRefused(t *testing.T) {
	_, err := NewClient(&config.RedisConnectionConfig{Address: "127.0.0.1:1", PasswordEnv: "ROUTER_REDIS_UNSET"}, Options{})
	require.ErrorContains(t, err, "ROUTER_REDIS_UNSET, which is unset or empty")
	_, err = NewClient(&config.RedisConnectionConfig{}, Options{})
	require.Error(t, err)
	_, err = NewClient(&config.RedisConnectionConfig{
		Address: "127.0.0.1:1", Sentinel: &config.RedisSentinelConfig{MasterName: "m", Addresses: []string{"127.0.0.1:2"}},
	}, Options{})
	require.ErrorContains(t, err, "not both")
	_, err = NewClient(&config.RedisConnectionConfig{Sentinel: &config.RedisSentinelConfig{Addresses: []string{"127.0.0.1:2"}}}, Options{})
	require.ErrorContains(t, err, "master_name")
}

func TestSentinelOptionsCarryEveryCredential(t *testing.T) {
	cfg := &config.RedisConnectionConfig{
		Username: "router", Database: 1,
		Sentinel: &config.RedisSentinelConfig{MasterName: " primary ", Addresses: []string{" s1:26379", "s2:26379 "}, Username: "watcher"},
	}
	opts := failoverOptions(cfg, "data", "watch", nil, Options{Timeout: 2 * time.Second, PoolSize: 7, MaxRetries: 5})
	require.Equal(t, "primary", opts.MasterName)
	require.Equal(t, []string{"s1:26379", "s2:26379"}, opts.SentinelAddrs)
	require.Equal(t, "watcher", opts.SentinelUsername)
	require.Equal(t, "watch", opts.SentinelPassword)
	require.Equal(t, "router", opts.Username)
	require.Equal(t, "data", opts.Password)
	require.Equal(t, 1, opts.DB)
	require.Equal(t, 2*time.Second, opts.ReadTimeout)
	require.Equal(t, 7, opts.PoolSize)
	require.Equal(t, 5, opts.MaxRetries)
}

// A store's own dial, read and write timeouts replace the shared one step by
// step, on a Sentinel connection and on one server alike.
func TestStepTimeoutsReplaceTheSharedOne(t *testing.T) {
	opts := Options{Timeout: 5 * time.Second, DialTimeout: time.Second, ReadTimeout: 2 * time.Second}
	sentinel := failoverOptions(&config.RedisConnectionConfig{
		Sentinel: &config.RedisSentinelConfig{MasterName: "primary", Addresses: []string{"s1:26379"}},
	}, "", "", nil, opts)
	server := serverOptions(&config.RedisConnectionConfig{Address: "r:6379"}, "", nil, opts)
	for _, got := range [][4]time.Duration{
		{sentinel.DialTimeout, sentinel.ReadTimeout, sentinel.WriteTimeout, sentinel.PoolTimeout},
		{server.DialTimeout, server.ReadTimeout, server.WriteTimeout, server.PoolTimeout},
	} {
		require.Equal(t, [4]time.Duration{time.Second, 2 * time.Second, 5 * time.Second, 5 * time.Second}, got)
	}
	none := failoverOptions(&config.RedisConnectionConfig{
		Sentinel: &config.RedisSentinelConfig{MasterName: "primary", Addresses: []string{"s1:26379"}},
	}, "", "", nil, Options{})
	require.Zero(t, none.DialTimeout, "unset timeouts keep go-redis's defaults")
}

// Through the Sentinels the client finds the primary, and when the Sentinels
// announce a new primary it writes there.
func TestTheClientFollowsThePrimaryTheSentinelsName(t *testing.T) {
	first, second := miniredis.RunT(t), miniredis.RunT(t)
	sentinel := startFakeSentinel(t, "primary", first.Addr())
	client, err := NewClient(&config.RedisConnectionConfig{
		Sentinel: &config.RedisSentinelConfig{MasterName: "primary", Addresses: []string{sentinel.addr()}},
	}, Options{Timeout: time.Second})
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })

	require.NoError(t, client.Set(t.Context(), "before", "1", 0).Err())
	require.Equal(t, "1", mustGet(t, first, "before"))

	sentinel.switchMaster(first.Addr(), second.Addr())
	first.Close()
	require.Eventually(t, func() bool {
		return client.Set(context.Background(), "after", "2", 0).Err() == nil && func() bool { v, _ := second.Get("after"); return v == "2" }()
	}, 10*time.Second, 50*time.Millisecond)
}

func TestSentinelCreateDoesNotReplayALostReply(t *testing.T) {
	primary := miniredis.RunT(t)
	sentinel := startFakeSentinel(t, "primary", primary.Addr())
	client, err := NewClient(&config.RedisConnectionConfig{
		Sentinel: &config.RedisSentinelConfig{MasterName: "primary", Addresses: []string{sentinel.addr()}},
	}, Options{MaxRetries: 3, Timeout: time.Second})
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })

	var writes atomic.Int32
	primary.Server().SetPreHook(func(peer *server.Peer, cmd string, args ...string) bool {
		if cmd == "SET" && writes.Add(1) == 1 {
			// Apply the create but close the connection before acknowledging it.
			if setErr := primary.Set(args[0], args[1]); setErr != nil {
				t.Error(setErr)
			}
			peer.Close()
			return true
		}
		return false
	})
	err = client.SetNX(t.Context(), "response", "value", time.Minute).Err()
	require.ErrorIs(t, err, io.EOF)
	require.EqualValues(t, 1, writes.Load())
	require.Equal(t, "value", mustGet(t, primary, "response"))
}

type afterCreateAttempt struct {
	redis.UniversalClient
	after func(context.Context, error)
}

func (c afterCreateAttempt) SetNX(ctx context.Context, key string, value any, expiration time.Duration) *redis.BoolCmd {
	cmd := c.UniversalClient.SetNX(ctx, key, value, expiration)
	c.after(ctx, cmd.Err())
	return cmd
}

func TestResponseStoreRetriesCreateAfterSentinelDiscovery(t *testing.T) {
	primary := miniredis.RunT(t)
	sentinel := startFakeSentinel(t, "primary", primary.Addr())
	sentinel.offline.Store(true)
	client, err := NewClient(&config.RedisConnectionConfig{
		Sentinel: &config.RedisSentinelConfig{MasterName: "primary", Addresses: []string{sentinel.addr()}},
	}, Options{MaxRetries: -1, Timeout: time.Second})
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })

	attempts := 0
	var firstDeadline time.Time
	restoreDiscovery := func(ctx context.Context, err error) {
		attempts++
		deadline, ok := ctx.Deadline()
		require.True(t, ok)
		if attempts == 1 {
			firstDeadline = deadline
			require.ErrorContains(t, err, "redis: all sentinels specified in configuration are unreachable")
			require.Zero(t, primary.CommandCount())
			sentinel.offline.Store(false)
		} else {
			require.Equal(t, firstDeadline, deadline)
		}
	}
	store, err := responsestore.OpenRedisStore(responsestore.StoreConfig{Client: afterCreateAttempt{client, restoreDiscovery}})
	require.NoError(t, err)
	const id = "resp_discovery"
	require.NoError(t, store.StoreResponse(t.Context(), &responseapi.StoredResponse{ID: id}))
	require.Equal(t, 2, attempts)
	got, err := store.GetResponse(t.Context(), id)
	require.NoError(t, err)
	require.Equal(t, id, got.ID)
}

// fakeSentinel answers the Sentinel commands go-redis's failover client sends,
// over RESP2, and announces +switch-master to its subscribers.
type fakeSentinel struct {
	t        *testing.T
	listener net.Listener
	name     string
	mu       sync.Mutex
	master   string
	subs     []net.Conn
	offline  atomic.Bool
}

func startFakeSentinel(t *testing.T, name, master string) *fakeSentinel {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	s := &fakeSentinel{t: t, listener: listener, name: name, master: master}
	t.Cleanup(func() { _ = listener.Close() })
	go func() {
		for {
			conn, err := listener.Accept()
			if err != nil {
				return
			}
			go s.serve(conn)
		}
	}()
	return s
}

func (s *fakeSentinel) addr() string { return s.listener.Addr().String() }

func (s *fakeSentinel) switchMaster(from, to string) {
	s.mu.Lock()
	s.master = to
	subs := append([]net.Conn(nil), s.subs...)
	s.mu.Unlock()
	fromHost, fromPort, _ := net.SplitHostPort(from)
	toHost, toPort, _ := net.SplitHostPort(to)
	payload := strings.Join([]string{s.name, fromHost, fromPort, toHost, toPort}, " ")
	for _, conn := range subs {
		_, _ = conn.Write([]byte(array(bulk("message"), bulk("+switch-master"), bulk(payload))))
	}
}

func (s *fakeSentinel) serve(conn net.Conn) {
	defer conn.Close()
	reader := bufio.NewReader(conn)
	for {
		args, err := readCommand(reader)
		if err != nil {
			return
		}
		command := strings.ToLower(args[0])
		switch {
		case command == "sentinel" && len(args) > 1 && strings.EqualFold(args[1], "get-master-addr-by-name"):
			if s.offline.Load() {
				return
			}
			s.mu.Lock()
			host, port, _ := net.SplitHostPort(s.master)
			s.mu.Unlock()
			_, _ = conn.Write([]byte(array(bulk(host), bulk(port))))
		case command == "sentinel":
			_, _ = conn.Write([]byte("*0\r\n"))
		case command == "subscribe":
			s.mu.Lock()
			s.subs = append(s.subs, conn)
			s.mu.Unlock()
			for i, channel := range args[1:] {
				_, _ = conn.Write([]byte(array(bulk("subscribe"), bulk(channel), ":"+strconv.Itoa(i+1)+"\r\n")))
			}
		case command == "ping":
			_, _ = conn.Write([]byte("+PONG\r\n"))
		case command == "hello":
			_, _ = conn.Write([]byte("-ERR unknown command 'HELLO'\r\n"))
		default:
			_, _ = conn.Write([]byte("+OK\r\n"))
		}
	}
}

func readCommand(reader *bufio.Reader) ([]string, error) {
	line, err := reader.ReadString('\n')
	if err != nil {
		return nil, err
	}
	if !strings.HasPrefix(line, "*") {
		return nil, fmt.Errorf("unexpected %q", line)
	}
	count, err := strconv.Atoi(strings.TrimSpace(line[1:]))
	if err != nil {
		return nil, err
	}
	args := make([]string, 0, count)
	for range count {
		header, err := reader.ReadString('\n')
		if err != nil {
			return nil, err
		}
		size, err := strconv.Atoi(strings.TrimSpace(header[1:]))
		if err != nil {
			return nil, err
		}
		buf := make([]byte, size+2)
		if _, err := io.ReadFull(reader, buf); err != nil {
			return nil, err
		}
		args = append(args, string(buf[:size]))
	}
	return args, nil
}

func mustGet(t *testing.T, server *miniredis.Miniredis, key string) string {
	t.Helper()
	value, err := server.Get(key)
	require.NoError(t, err)
	return value
}

func bulk(value string) string { return "$" + strconv.Itoa(len(value)) + "\r\n" + value + "\r\n" }

func array(items ...string) string {
	return "*" + strconv.Itoa(len(items)) + "\r\n" + strings.Join(items, "")
}
