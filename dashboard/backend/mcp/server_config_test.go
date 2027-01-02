package mcp

import "testing"

func TestOperationTimeoutUsesAValidConfiguredValue(t *testing.T) {
	t.Parallel()

	for _, test := range []struct {
		name    string
		options *ServerOptions
		want    int64
	}{
		{name: "omitted", want: defaultOperationTimeoutMilliseconds},
		{name: "zero legacy", options: &ServerOptions{}, want: defaultOperationTimeoutMilliseconds},
		{
			name:    "configured",
			options: &ServerOptions{Timeout: 1_234},
			want:    1_234,
		},
		{
			name:    "negative legacy",
			options: &ServerOptions{Timeout: -1},
			want:    defaultOperationTimeoutMilliseconds,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			client, err := NewClient(&ServerConfig{Options: test.options})
			if err != nil {
				t.Fatal(err)
			}
			if got := client.operationTimeout().Milliseconds(); got != test.want {
				t.Fatalf("operationTimeout() = %dms, want %dms", got, test.want)
			}
		})
	}
}

func TestValidateServerConfigTimeout(t *testing.T) {
	t.Parallel()

	base := ServerConfig{
		Name:       "Timeout server",
		Transport:  TransportStdio,
		Connection: ConnectionConfig{Command: "server"},
	}

	t.Run("default without options", func(t *testing.T) {
		if err := ValidateServerConfig(&base); err != nil {
			t.Fatalf("ValidateServerConfig() with omitted options: %v", err)
		}
	})

	t.Run("positive whole milliseconds", func(t *testing.T) {
		config := base
		config.Options = &ServerOptions{Timeout: 12_345}
		if err := ValidateServerConfig(&config); err != nil {
			t.Fatalf("ValidateServerConfig() with valid timeout: %v", err)
		}
	})

	for _, test := range []struct {
		name    string
		timeout int
	}{
		{name: "zero", timeout: 0},
		{name: "negative", timeout: -1},
	} {
		t.Run(test.name, func(t *testing.T) {
			config := base
			config.Options = &ServerOptions{Timeout: test.timeout}
			if err := ValidateServerConfig(&config); err == nil {
				t.Fatalf("ValidateServerConfig() accepted timeout %d", test.timeout)
			}
		})
	}

	maxTimeout := maxOperationTimeoutMilliseconds
	maxInt := int64(^uint(0) >> 1)
	if maxInt > maxTimeout {
		config := base
		config.Options = &ServerOptions{Timeout: int(maxTimeout + 1)}
		if err := ValidateServerConfig(&config); err == nil {
			t.Fatal("ValidateServerConfig() accepted a timeout too large for time.Duration")
		}
	}
}
