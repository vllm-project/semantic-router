//go:build !windows

package memory

import (
	"context"
	"net"
	"sync/atomic"
	"testing"
	"time"

	"github.com/milvus-io/milvus-proto/go-api/v2/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v2/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v2/schemapb"
	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// The second RPC succeeds, so checking only the error returned by the SDK
// would miss a replay of the stale row.
type memoryUpsertServer struct {
	milvuspb.UnimplementedMilvusServiceServer
	calls atomic.Int32
	first *milvuspb.MutationResult
	err   error
}

func (s *memoryUpsertServer) DescribeCollection(_ context.Context, req *milvuspb.DescribeCollectionRequest) (*milvuspb.DescribeCollectionResponse, error) {
	return &milvuspb.DescribeCollectionResponse{
		Status: &commonpb.Status{}, CollectionID: 42,
		Schema: memoryCollectionSchema(req.GetCollectionName(), 384).ProtoMessage(),
	}, nil
}

func (s *memoryUpsertServer) Upsert(context.Context, *milvuspb.UpsertRequest) (*milvuspb.MutationResult, error) {
	if s.calls.Add(1) == 1 {
		return s.first, s.err
	}
	return &milvuspb.MutationResult{
		Status: &commonpb.Status{},
		IDs:    &schemapb.IDs{IdField: &schemapb.IDs_StrId{StrId: &schemapb.StringArray{Data: []string{"row"}}}},
	}, nil
}

func TestMilvusStore_UpdateUpsertDoesNotReplay(t *testing.T) {
	const retryPolicy = `{"methodConfig":[{"name":[{"service":"milvus.proto.milvus.MilvusService","method":"Upsert"}],
		"retryPolicy":{"maxAttempts":2,"initialBackoff":"0.01s","maxBackoff":"0.01s","backoffMultiplier":1.0,"retryableStatusCodes":["UNAVAILABLE"]}}]}`
	for _, tc := range []struct {
		name      string
		code      codes.Code
		reply     *milvuspb.MutationResult
		grpcRetry bool
	}{
		{name: "unavailable", code: codes.Unavailable},
		{name: "gRPC retry policy", code: codes.Unavailable, grpcRetry: true},
		{name: "response too large", code: codes.ResourceExhausted},
		{name: "response truncated", code: codes.Internal},
		{name: "unknown outcome", code: codes.Unknown},
		{name: "missing status", reply: &milvuspb.MutationResult{}},
		{name: "rate limit", reply: &milvuspb.MutationResult{Status: &commonpb.Status{
			ErrorCode: commonpb.ErrorCode_RateLimit, Reason: "rate limit",
		}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			listener, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			service := &memoryUpsertServer{first: tc.reply, err: status.Error(tc.code, "lost reply")}
			server := grpc.NewServer()
			milvuspb.RegisterMilvusServiceServer(server, service)
			go func() { _ = server.Serve(listener) }()
			defer server.Stop()

			config := client.Config{Address: listener.Addr().String(), DisableConn: true}
			if tc.grpcRetry {
				config.DialOptions = []grpc.DialOption{grpc.WithDefaultServiceConfig(retryPolicy)}
			}
			sdk, err := client.NewClient(ctx, config)
			require.NoError(t, err)
			defer sdk.Close()
			store := &MilvusStore{client: sdk, maxRetries: DefaultMaxRetries}
			err = store.upsert(ctx, "memories", &Memory{ID: "row", UserID: "owner", Content: "original", Embedding: memoryUpdateUnitVector(0)})
			require.EqualValues(t, 1, service.calls.Load())
			require.Error(t, err)
			if tc.reply.GetStatus() == nil {
				require.ErrorIs(t, err, errMilvusUpdateUnconfirmed)
				if tc.code != codes.OK {
					require.Equal(t, tc.code, status.Code(err))
				}
			} else {
				require.NotErrorIs(t, err, errMilvusUpdateUnconfirmed)
				require.ErrorContains(t, err, "rate limit")
			}
		})
	}
}
