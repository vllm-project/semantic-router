package config

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"

// LooperConfig defines configuration for multi-model execution.
type LooperConfig struct {
	// EntrypointModels is the resolved virtual-model inventory for recursion guards.
	EntrypointModels []string `yaml:"-"`
	// Endpoint points a connector client built in code at a chat completions
	// URL; the Router's Loopers make their model calls in process.
	Endpoint           string                `yaml:"-"`
	GRPCMaxMsgSizeMB   int                   `yaml:"grpc_max_msg_size_mb,omitempty"`
	MaxResponseBytesMB int                   `yaml:"max_response_bytes_mb,omitempty"`
	TimeoutSeconds     int                   `yaml:"timeout_seconds,omitempty"`
	Headers            map[string]string     `yaml:"headers,omitempty"`
	Flow               FlowRuntimeConfig     `yaml:"flow,omitempty"`
	Streaming          LooperStreamingConfig `yaml:"streaming,omitempty"`
}

type LooperStreamingConfig struct {
	Enabled *bool `yaml:"enabled,omitempty"`
}

func (l *LooperConfig) IsStreamingEnabled() bool {
	if l == nil || l.Streaming.Enabled == nil {
		return false
	}
	return *l.Streaming.Enabled
}

func (l *LooperConfig) GetTimeout() int {
	if l.TimeoutSeconds <= 0 {
		return 30
	}
	return l.TimeoutSeconds
}

// grpcEnvelopeHeadroomBytes leaves room for the ExtProc message fields that
// travel with a request body.
const grpcEnvelopeHeadroomBytes = 1 << 20

// defaultGRPCMaxMsgSize admits every body the protocol codec accepts, because
// Envoy sends a buffered request body to ExtProc as a single message.
var defaultGRPCMaxMsgSize = llmprotocol.DefaultPolicy().Limits.BodyBytes + grpcEnvelopeHeadroomBytes

func (l *LooperConfig) GetGRPCMaxMsgSize() int {
	if l.GRPCMaxMsgSizeMB <= 0 {
		return defaultGRPCMaxMsgSize
	}
	return l.GRPCMaxMsgSizeMB * 1024 * 1024
}

// DefaultMaxResponseBytes caps a single upstream model response body when no
// explicit max_response_bytes_mb is configured (32 MiB). A single chat
// completion never approaches this, but it bounds a huge or malicious upstream
// response so it cannot exhaust router memory.
const DefaultMaxResponseBytes int64 = 32 * 1024 * 1024

// GetMaxResponseBytes returns the per-response read ceiling in bytes, falling
// back to DefaultMaxResponseBytes when unset or non-positive.
func (l *LooperConfig) GetMaxResponseBytes() int64 {
	if l.MaxResponseBytesMB <= 0 {
		return DefaultMaxResponseBytes
	}
	return int64(l.MaxResponseBytesMB) * 1024 * 1024
}

// RedisConfig defines the complete configuration structure for Redis cache backend.
type RedisConfig struct {
	Connection struct {
		Host     string `json:"host" yaml:"host"`
		Port     int    `json:"port" yaml:"port"`
		Database int    `json:"database" yaml:"database"`
		Password string `json:"password" yaml:"password"`
		Timeout  int    `json:"timeout" yaml:"timeout"`
		TLS      struct {
			Enabled  bool   `json:"enabled" yaml:"enabled"`
			CertFile string `json:"cert_file" yaml:"cert_file"`
			KeyFile  string `json:"key_file" yaml:"key_file"`
			CAFile   string `json:"ca_file" yaml:"ca_file"`
		} `json:"tls" yaml:"tls"`
	} `json:"connection" yaml:"connection"`
	Index struct {
		Name        string `json:"name" yaml:"name"`
		Prefix      string `json:"prefix" yaml:"prefix"`
		VectorField struct {
			Name       string `json:"name" yaml:"name"`
			Dimension  int    `json:"dimension" yaml:"dimension"`
			MetricType string `json:"metric_type" yaml:"metric_type"`
		} `json:"vector_field" yaml:"vector_field"`
		IndexType string `json:"index_type" yaml:"index_type"`
		Params    struct {
			M              int `json:"M" yaml:"M"`
			EfConstruction int `json:"efConstruction" yaml:"efConstruction"`
		} `json:"params" yaml:"params"`
	} `json:"index" yaml:"index"`
	Search struct {
		TopK int `json:"topk" yaml:"topk"`
	} `json:"search" yaml:"search"`
	Development struct {
		DropIndexOnStartup bool `json:"drop_index_on_startup" yaml:"drop_index_on_startup"`
		AutoCreateIndex    bool `json:"auto_create_index" yaml:"auto_create_index"`
	} `json:"development" yaml:"development"`
	Logging struct {
		Level string `json:"level" yaml:"level"`
	} `json:"logging" yaml:"logging"`
}

// ValkeyConfig defines the complete configuration structure for Valkey cache backend.
// It shares the exact field layout and tags of RedisConfig while remaining a distinct named Go type.
type ValkeyConfig RedisConfig

// MilvusConfig defines the complete configuration structure for Milvus cache backend.
type MilvusConfig struct {
	Connection struct {
		Host     string `json:"host" yaml:"host"`
		Port     int    `json:"port" yaml:"port"`
		Database string `json:"database" yaml:"database"`
		Timeout  int    `json:"timeout" yaml:"timeout"`
		Auth     struct {
			Enabled  bool   `json:"enabled" yaml:"enabled"`
			Username string `json:"username" yaml:"username"`
			Password string `json:"password" yaml:"password"`
		} `json:"auth" yaml:"auth"`
		TLS struct {
			Enabled  bool   `json:"enabled" yaml:"enabled"`
			CertFile string `json:"cert_file" yaml:"cert_file"`
			KeyFile  string `json:"key_file" yaml:"key_file"`
			CAFile   string `json:"ca_file" yaml:"ca_file"`
		} `json:"tls" yaml:"tls"`
	} `json:"connection" yaml:"connection"`
	Collection struct {
		Name        string `json:"name" yaml:"name"`
		Description string `json:"description" yaml:"description"`
		VectorField struct {
			Name       string `json:"name" yaml:"name"`
			Dimension  int    `json:"dimension" yaml:"dimension"`
			MetricType string `json:"metric_type" yaml:"metric_type"`
		} `json:"vector_field" yaml:"vector_field"`
		Index struct {
			Type   string `json:"type" yaml:"type"`
			Params struct {
				M              int `json:"M" yaml:"M"`
				EfConstruction int `json:"efConstruction" yaml:"efConstruction"`
			} `json:"params" yaml:"params"`
		} `json:"index" yaml:"index"`
	} `json:"collection" yaml:"collection"`
	Search struct {
		Params struct {
			Ef int `json:"ef" yaml:"ef"`
		} `json:"params" yaml:"params"`
		TopK             int    `json:"topk" yaml:"topk"`
		ConsistencyLevel string `json:"consistency_level" yaml:"consistency_level"`
	} `json:"search" yaml:"search"`
	Logging struct {
		Level string `json:"level" yaml:"level"`
	} `json:"logging" yaml:"logging"`
	Development struct {
		DropCollectionOnStartup bool `json:"drop_collection_on_startup" yaml:"drop_collection_on_startup"`
		AutoCreateCollection    bool `json:"auto_create_collection" yaml:"auto_create_collection"`
	} `json:"development" yaml:"development"`
}

// ResponseCacheStoreConfig says where the response cache keeps entries. A
// response_cache plugin turns caching on.
type ResponseCacheStoreConfig struct {
	BackendType string `yaml:"backend_type,omitempty"`
	// InUse is set at load when a response_cache plugin uses the store.
	InUse          bool               `yaml:"-" json:"-"`
	MaxEntries     int                `yaml:"max_entries,omitempty"`
	TTLSeconds     int                `yaml:"ttl_seconds"`
	EvictionPolicy string             `yaml:"eviction_policy,omitempty"`
	ShadowCache    *ShadowCacheConfig `yaml:"shadow_cache,omitempty"`
	Redis          *RedisConfig       `yaml:"redis,omitempty"`
	Valkey         *ValkeyConfig      `yaml:"valkey,omitempty"`
	Milvus         *MilvusConfig      `yaml:"milvus,omitempty"`
	Qdrant         *QdrantConfig      `yaml:"qdrant,omitempty"`
	// Embedding names the deployment semantic reuse embeds with.
	Embedding *EmbeddingBinding `yaml:"embedding,omitempty"`
}

// SemanticCache is retained for source compatibility.
type SemanticCache = ResponseCacheStoreConfig

// ShadowCacheConfig configures optional parameters for the coordinated
// counterfactual eviction policy ("shadowcache") on the in-memory response
// cache. Unset or zero values fall back to validated runtime defaults.
type ShadowCacheConfig struct {
	// PrefixCap is the estimated downstream GPU KV prefix-cache capacity in documents.
	PrefixCap int `yaml:"prefix_cap,omitempty" json:"prefix_cap,omitempty"`
	// WindowSize is the sliding counterfactual replay window length.
	WindowSize int `yaml:"window_size,omitempty" json:"window_size,omitempty"`
	// SampleK bounds candidate eviction replays; 0 uses the default (16) and negative values run exhaustive replay.
	SampleK int `yaml:"sample_k,omitempty" json:"sample_k,omitempty"`
	// EvalInterval runs counterfactual replay every T misses on a full cache.
	EvalInterval int `yaml:"eval_interval,omitempty" json:"eval_interval,omitempty"`
	// MarginPMult scales the variance-adjusted hysteresis margin before swapping.
	MarginPMult float64 `yaml:"margin_p_mult,omitempty" json:"margin_p_mult,omitempty"`
	// DefaultPPer1K is the fallback cold-prefill cost per 1,024 prompt tokens when auto-calibration is off.
	DefaultPPer1K float64 `yaml:"default_p_per_1k,omitempty" json:"default_p_per_1k,omitempty"`
	// DefaultR is the fallback warm-decode cost when auto-calibration is off.
	DefaultR float64 `yaml:"default_r,omitempty" json:"default_r,omitempty"`
	// AutoCalibratePR learns prefill/decode costs online from observed warm/cold upstream latencies.
	AutoCalibratePR *bool `yaml:"auto_calibrate_pr,omitempty" json:"auto_calibrate_pr,omitempty"`
	// RequireRecentNonHarm enforces a split-window recency consistency guard before swapping.
	RequireRecentNonHarm bool `yaml:"require_recent_non_harm,omitempty" json:"require_recent_non_harm,omitempty"`
}

// QdrantConfig defines the complete configuration structure for Qdrant cache backend.
type QdrantConfig struct {
	Host           string `yaml:"host"`
	Port           int    `yaml:"port,omitempty"`
	APIKey         string `yaml:"api_key,omitempty"`
	UseTLS         bool   `yaml:"use_tls,omitempty"`
	ConnectTimeout int    `yaml:"connect_timeout,omitempty"`
	CollectionName string `yaml:"collection_name,omitempty"`
}

// DefaultMemorySimilarityThreshold applies when no memory similarity threshold is configured.
const DefaultMemorySimilarityThreshold float32 = 0.70

// MemoryConfig says where memories are kept and how they are recalled by
// default. A context plugin's memory source turns memory on.
type MemoryConfig struct {
	// InUse is set at load when a context plugin recalls memories.
	InUse          bool                    `yaml:"-" json:"-"`
	Backend        string                  `yaml:"backend,omitempty"`
	AutoStore      bool                    `yaml:"auto_store,omitempty"`
	DisabledRoutes []string                `yaml:"disabled_routes,omitempty"`
	DisabledModels []string                `yaml:"disabled_models,omitempty"`
	Milvus         MemoryMilvusConfig      `yaml:"milvus,omitempty"`
	Valkey         *MemoryValkeyConfig     `yaml:"valkey,omitempty"`
	Qdrant         *MemoryQdrantConfig     `yaml:"qdrant,omitempty"`
	RedisCache     *MemoryRedisCacheConfig `yaml:"redis_cache,omitempty"`
	// Embedding names the deployment memories are embedded with.
	Embedding                  *EmbeddingBinding       `yaml:"embedding,omitempty"`
	DefaultRetrievalLimit      int                     `yaml:"default_retrieval_limit"`
	DefaultSimilarityThreshold float32                 `yaml:"default_similarity_threshold,omitempty"`
	HybridSearch               bool                    `yaml:"hybrid_search,omitempty"`
	HybridMode                 string                  `yaml:"hybrid_mode,omitempty"`
	AdaptiveThreshold          bool                    `yaml:"adaptive_threshold,omitempty"`
	Reflection                 MemoryReflectionConfig  `yaml:"reflection,omitempty"`
	Persistence                MemoryPersistenceConfig `yaml:"persistence,omitempty"`
	// QueryRewrite names the openai_chat deployment that rewrites a query
	// with its conversation before memory search.
	QueryRewrite *MemoryQueryRewriteConfig `yaml:"query_rewrite,omitempty"`
}

// MemoryQueryRewriteConfig names the deployment that rewrites memory search
// queries.
type MemoryQueryRewriteConfig struct {
	Deployment string `yaml:"deployment"`
}

// MemoryPersistenceConfig bounds asynchronous response memory writes.
type MemoryPersistenceConfig struct {
	TimeoutSeconds       int `yaml:"timeout_seconds,omitempty"`
	Concurrency          int `yaml:"concurrency,omitempty"`
	Queue                int `yaml:"queue,omitempty"`
	ShutdownGraceSeconds int `yaml:"shutdown_grace_seconds,omitempty"`
}

// MemoryRedisCacheConfig configures an optional Redis hot cache in front of Milvus retrieval.
type MemoryRedisCacheConfig struct {
	Enabled    bool   `yaml:"enabled,omitempty"`
	Address    string `yaml:"address,omitempty"`
	TTLSeconds int    `yaml:"ttl_seconds,omitempty"`
	DB         int    `yaml:"db,omitempty"`
	KeyPrefix  string `yaml:"key_prefix,omitempty"`
	Password   string `yaml:"password,omitempty"`
}

type MemoryReflectionConfig struct {
	Enabled          *bool    `yaml:"enabled,omitempty" json:"enabled,omitempty"`
	Algorithm        string   `yaml:"algorithm,omitempty" json:"algorithm,omitempty"`
	MaxInjectTokens  int      `yaml:"max_inject_tokens,omitempty" json:"max_inject_tokens,omitempty"`
	RecencyDecayDays int      `yaml:"recency_decay_days,omitempty" json:"recency_decay_days,omitempty"`
	DedupThreshold   float32  `yaml:"dedup_threshold,omitempty" json:"dedup_threshold,omitempty"`
	BlockPatterns    []string `yaml:"block_patterns,omitempty" json:"block_patterns,omitempty"`
}

func (c MemoryReflectionConfig) ReflectionEnabled() bool {
	if c.Enabled != nil {
		return *c.Enabled
	}
	return true
}

type MemoryMilvusConfig struct {
	Address       string `yaml:"address"`
	Collection    string `yaml:"collection,omitempty"`
	Dimension     int    `yaml:"dimension,omitempty"`
	NumPartitions int    `yaml:"num_partitions,omitempty"`
}

// MemoryValkeyConfig holds configuration for the Valkey memory store backend.
// Uses Valkey with the Search module for vector similarity operations.
type MemoryValkeyConfig struct {
	// Host is the Valkey server hostname (default "localhost").
	Host string `yaml:"host"`
	// Port is the Valkey server port (default 6379).
	Port int `yaml:"port"`
	// Database number (default 0).
	Database int `yaml:"database"`
	// Password for Valkey authentication (optional).
	Password string `yaml:"password,omitempty"`
	// Timeout is the connection/request timeout in seconds (default 10).
	Timeout int `yaml:"timeout"`
	// CollectionPrefix is the prefix for hash keys (default "mem:").
	CollectionPrefix string `yaml:"collection_prefix,omitempty"`
	// IndexName is the FT index name (default "mem_idx").
	IndexName string `yaml:"index_name,omitempty"`
	// Dimension is the embedding vector dimension (default 384).
	Dimension int `yaml:"dimension,omitempty"`
	// MetricType is the distance metric: "COSINE", "L2", or "IP" (default "COSINE").
	MetricType string `yaml:"metric_type,omitempty"`
	// IndexM is the HNSW M parameter (default 16).
	IndexM int `yaml:"index_m,omitempty"`
	// IndexEfConstruction is the HNSW efConstruction parameter (default 256).
	IndexEfConstruction int `yaml:"index_ef_construction,omitempty"`
	// TLSEnabled enables TLS for the Valkey connection.
	TLSEnabled bool `yaml:"tls_enabled,omitempty"`
	// TLSCAPath is the path to a PEM-encoded CA certificate file for server verification.
	// When empty and TLS is enabled, the system's default trust store is used.
	TLSCAPath string `yaml:"tls_ca_path,omitempty"`
	// TLSInsecureSkipVerify skips server certificate verification (development only).
	TLSInsecureSkipVerify bool `yaml:"tls_insecure_skip_verify,omitempty"`
}

// MemoryQdrantConfig holds configuration for the Qdrant memory store backend.
type MemoryQdrantConfig struct {
	Host           string `yaml:"host"`
	Port           int    `yaml:"port,omitempty"`
	APIKey         string `yaml:"api_key,omitempty"`
	UseTLS         bool   `yaml:"use_tls,omitempty"`
	ConnectTimeout int    `yaml:"connect_timeout,omitempty"`
	Collection     string `yaml:"collection,omitempty"`
	Dimension      int    `yaml:"dimension,omitempty"`
}

// ResponseAPIConfig controls response and conversation history storage.
// An omitted StoreBackend is "redis" when the Redis block names a server, as a
// configuration written when Redis was the default does, and "memory"
// otherwise, which needs no service but loses all history when the router
// process exits. vllm-sr serve selects the Redis it runs when the
// configuration names no store.
type ResponseAPIConfig struct {
	Enabled      bool                   `yaml:"enabled"`
	StoreBackend string                 `yaml:"store_backend,omitempty"`
	TTLSeconds   int                    `yaml:"ttl_seconds"`
	MaxResponses int                    `yaml:"max_responses"`
	Redis        ResponseAPIRedisConfig `yaml:"redis,omitempty"`
	// Encryption seals what the Redis store keeps.
	Encryption *ResponseAPIEncryptionConfig `yaml:"encryption,omitempty" json:"encryption,omitempty"`
}

// withDefaultStoreBackend resolves an omitted StoreBackend.
func (c ResponseAPIConfig) withDefaultStoreBackend() ResponseAPIConfig {
	if c.StoreBackend != "" {
		return c
	}
	c.StoreBackend = "memory"
	if c.Redis.Address != "" || len(c.Redis.ClusterAddresses) > 0 || c.Redis.ConfigPath != "" {
		c.StoreBackend = "redis"
	}
	return c
}

type ResponseAPIRedisConfig struct {
	Address          string   `yaml:"address,omitempty" json:"address,omitempty"`
	Password         string   `yaml:"password,omitempty" json:"password,omitempty"`
	DB               int      `yaml:"db" json:"db"`
	KeyPrefix        string   `yaml:"key_prefix,omitempty" json:"key_prefix,omitempty"`
	ClusterMode      bool     `yaml:"cluster_mode,omitempty" json:"cluster_mode,omitempty"`
	ClusterAddresses []string `yaml:"cluster_addresses,omitempty" json:"cluster_addresses,omitempty"`
	PoolSize         int      `yaml:"pool_size,omitempty" json:"pool_size,omitempty"`
	MinIdleConns     int      `yaml:"min_idle_conns,omitempty" json:"min_idle_conns,omitempty"`
	MaxRetries       int      `yaml:"max_retries,omitempty" json:"max_retries,omitempty"`
	DialTimeout      int      `yaml:"dial_timeout,omitempty" json:"dial_timeout,omitempty"`
	ReadTimeout      int      `yaml:"read_timeout,omitempty" json:"read_timeout,omitempty"`
	WriteTimeout     int      `yaml:"write_timeout,omitempty" json:"write_timeout,omitempty"`
	// FailoverBudget bounds, in seconds, how long one store operation waits
	// out a failover (a Sentinel promotion, NOREPLICAS); 0 keeps 10 s.
	FailoverBudget int    `yaml:"failover_budget,omitempty" json:"failover_budget,omitempty"`
	TLSEnabled     bool   `yaml:"tls_enabled,omitempty" json:"tls_enabled,omitempty"`
	TLSCertPath    string `yaml:"tls_cert_path,omitempty" json:"tls_cert_path,omitempty"`
	TLSKeyPath     string `yaml:"tls_key_path,omitempty" json:"tls_key_path,omitempty"`
	TLSCAPath      string `yaml:"tls_ca_path,omitempty" json:"tls_ca_path,omitempty"`
	ConfigPath     string `yaml:"config_path,omitempty" json:"config_path,omitempty"`
}

// RouterReplayConfig says where routing-decision replay records are stored.
// A router_replay plugin turns recording on and says what a record captures.
// Supported backends: "file", "postgres", "redis", "milvus", "qdrant",
// "memory". The default, "file", writes each record that holds no prompt or
// body text once its request ends to .vllm-sr/router-replay.jsonl in the
// configuration's directory, at most 1,000 of them, and keeps them in memory
// where a plugin captures text, that directory cannot be written or another
// process holds the file. Shared or production deployments should configure
// postgres or redis.
type RouterReplayConfig struct {
	StoreBackend string                      `json:"store_backend,omitempty" yaml:"store_backend,omitempty"`
	TTLSeconds   int                         `json:"ttl_seconds" yaml:"ttl_seconds"`
	AsyncWrites  bool                        `json:"async_writes,omitempty" yaml:"async_writes,omitempty"`
	Redis        *RouterReplayRedisConfig    `json:"redis,omitempty" yaml:"redis,omitempty"`
	Postgres     *RouterReplayPostgresConfig `json:"postgres,omitempty" yaml:"postgres,omitempty"`
	Milvus       *RouterReplayMilvusConfig   `json:"milvus,omitempty" yaml:"milvus,omitempty"`
	Qdrant       *RouterReplayQdrantConfig   `json:"qdrant,omitempty" yaml:"qdrant,omitempty"`
}

// RouterReplayStoreBackends are the store_backend values Router Replay can
// create; an empty one picks the default.
func RouterReplayStoreBackends() []string {
	return []string{"file", "memory", "redis", "postgres", "milvus", "qdrant"}
}

type RouterReplayRedisConfig struct {
	Address       string `json:"address" yaml:"address"`
	DB            int    `json:"db,omitempty" yaml:"db,omitempty"`
	Password      string `json:"password,omitempty" yaml:"password,omitempty"`
	UseTLS        bool   `json:"use_tls,omitempty" yaml:"use_tls,omitempty"`
	TLSSkipVerify bool   `json:"tls_skip_verify,omitempty" yaml:"tls_skip_verify,omitempty"`
	MaxRetries    int    `json:"max_retries,omitempty" yaml:"max_retries,omitempty"`
	PoolSize      int    `json:"pool_size,omitempty" yaml:"pool_size,omitempty"`
	KeyPrefix     string `json:"key_prefix,omitempty" yaml:"key_prefix,omitempty"`
}

type RouterReplayPostgresConfig struct {
	Host            string `json:"host" yaml:"host"`
	Port            int    `json:"port,omitempty" yaml:"port,omitempty"`
	Database        string `json:"database" yaml:"database"`
	User            string `json:"user" yaml:"user"`
	Password        string `json:"password,omitempty" yaml:"password,omitempty"`
	SSLMode         string `json:"ssl_mode,omitempty" yaml:"ssl_mode,omitempty"`
	MaxOpenConns    int    `json:"max_open_conns,omitempty" yaml:"max_open_conns,omitempty"`
	MaxIdleConns    int    `json:"max_idle_conns,omitempty" yaml:"max_idle_conns,omitempty"`
	ConnMaxLifetime int    `json:"conn_max_lifetime,omitempty" yaml:"conn_max_lifetime,omitempty"`
	TableName       string `json:"table_name,omitempty" yaml:"table_name,omitempty"`
}

type RouterReplayMilvusConfig struct {
	Address          string `json:"address" yaml:"address"`
	Username         string `json:"username,omitempty" yaml:"username,omitempty"`
	Password         string `json:"password,omitempty" yaml:"password,omitempty"`
	CollectionName   string `json:"collection_name,omitempty" yaml:"collection_name,omitempty"`
	ConsistencyLevel string `json:"consistency_level,omitempty" yaml:"consistency_level,omitempty"`
	ShardNum         int    `json:"shard_num,omitempty" yaml:"shard_num,omitempty"`
}

type RouterReplayQdrantConfig struct {
	Host           string `json:"host" yaml:"host"`
	Port           int    `json:"port,omitempty" yaml:"port,omitempty"`
	APIKey         string `json:"api_key,omitempty" yaml:"api_key,omitempty"`
	UseTLS         bool   `json:"use_tls,omitempty" yaml:"use_tls,omitempty"`
	CollectionName string `json:"collection_name,omitempty" yaml:"collection_name,omitempty"`
}
