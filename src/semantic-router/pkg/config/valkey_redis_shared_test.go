package config

import (
	"encoding/json"
	"reflect"
	"testing"

	"gopkg.in/yaml.v2"
)

func TestRedisAndValkeyConfigShareLayoutAsDistinctTypes(t *testing.T) {
	redisType := reflect.TypeOf(RedisConfig{})
	valkeyType := reflect.TypeOf(ValkeyConfig{})

	if redisType == valkeyType {
		t.Fatal("RedisConfig and ValkeyConfig must remain distinct named Go types")
	}

	if redisType.NumField() != valkeyType.NumField() {
		t.Fatalf("field count mismatch: RedisConfig=%d ValkeyConfig=%d", redisType.NumField(), valkeyType.NumField())
	}

	for i := 0; i < redisType.NumField(); i++ {
		rf := redisType.Field(i)
		vf := valkeyType.Field(i)
		if rf.Name != vf.Name || rf.Type != vf.Type || rf.Tag != vf.Tag {
			t.Fatalf("field %d mismatch: Redis=%+v Valkey=%+v", i, rf, vf)
		}
	}

	sampleYAML := `
connection:
  host: cache.internal
  port: 6379
  database: 2
  password: secret
  timeout: 15
  tls:
    enabled: true
    cert_file: /etc/tls/client.crt
    key_file: /etc/tls/client.key
    ca_file: /etc/tls/ca.crt
index:
  name: idx
  prefix: "doc:"
  vector_field:
    name: embedding
    dimension: 768
    metric_type: COSINE
  index_type: HNSW
  params:
    M: 16
    efConstruction: 200
search:
  topk: 5
development:
  drop_index_on_startup: true
  auto_create_index: true
logging:
  level: debug
`

	var redisCfg RedisConfig
	if err := yaml.Unmarshal([]byte(sampleYAML), &redisCfg); err != nil {
		t.Fatalf("yaml.Unmarshal into RedisConfig failed: %v", err)
	}

	var valkeyCfg ValkeyConfig
	if err := yaml.Unmarshal([]byte(sampleYAML), &valkeyCfg); err != nil {
		t.Fatalf("yaml.Unmarshal into ValkeyConfig failed: %v", err)
	}

	if !reflect.DeepEqual(redisCfg, RedisConfig(valkeyCfg)) {
		t.Fatalf("YAML unmarshal mismatch:\nredis:  %+v\nvalkey: %+v", redisCfg, valkeyCfg)
	}

	redisJSON, err := json.Marshal(redisCfg)
	if err != nil {
		t.Fatalf("json.Marshal RedisConfig failed: %v", err)
	}
	valkeyJSON, err := json.Marshal(valkeyCfg)
	if err != nil {
		t.Fatalf("json.Marshal ValkeyConfig failed: %v", err)
	}
	if string(redisJSON) != string(valkeyJSON) {
		t.Fatalf("JSON marshal mismatch:\nredis:  %s\nvalkey: %s", redisJSON, valkeyJSON)
	}
}
