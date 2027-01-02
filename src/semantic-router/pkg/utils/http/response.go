package http

import (
	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

func KeystoneHeaderOptions(path string) []*core.HeaderValueOption {
	return []*core.HeaderValueOption{
		{Header: &core.HeaderValue{Key: headers.VSRSchemaVersion, RawValue: []byte(headers.SchemaVersionValue)}},
		{Header: &core.HeaderValue{Key: headers.VSRResponsePath, RawValue: []byte(path)}},
	}
}

func CreateFastResponseWithBody(responseBody []byte, contentType, responsePath string) *ext_proc.ProcessingResponse {
	setHeaders := []*core.HeaderValueOption{
		{Header: &core.HeaderValue{Key: "content-type", RawValue: []byte(contentType)}},
	}
	setHeaders = append(setHeaders, KeystoneHeaderOptions(responsePath)...)
	return createImmediateOK(responseBody, setHeaders)
}

// CreateCacheHitResponseWithBody wraps a cached public response already
// encoded by the protocol layer, with its content-type and the keystone
// headers of the cache path.
func CreateCacheHitResponseWithBody(responseBody []byte, contentType string) *ext_proc.ProcessingResponse {
	setHeaders := []*core.HeaderValueOption{
		{Header: &core.HeaderValue{Key: "content-type", RawValue: []byte(contentType)}},
	}
	setHeaders = append(setHeaders, KeystoneHeaderOptions(headers.ResponsePathCache)...)
	return createImmediateOK(responseBody, setHeaders)
}

func createImmediateOK(body []byte, setHeaders []*core.HeaderValueOption) *ext_proc.ProcessingResponse {
	return &ext_proc.ProcessingResponse{
		Response: &ext_proc.ProcessingResponse_ImmediateResponse{
			ImmediateResponse: &ext_proc.ImmediateResponse{
				Status:  &typev3.HttpStatus{Code: typev3.StatusCode_OK},
				Headers: &ext_proc.HeaderMutation{SetHeaders: setHeaders},
				Body:    body,
			},
		},
	}
}
