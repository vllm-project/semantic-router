/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package vectorstore

import (
	"context"
	"fmt"
)

func (v *ValkeyBackend) deleteKeysByPrefix(ctx context.Context, prefix string) error {
	cursor := "0"
	pattern := prefix + "*"
	for {
		result, err := v.client.CustomCommand(ctx, []string{"SCAN", cursor, "MATCH", pattern, "COUNT", "100"})
		if err != nil {
			return fmt.Errorf("scan collection keys: %w", err)
		}
		arr, ok := result.([]interface{})
		if !ok || len(arr) < 2 {
			return fmt.Errorf("invalid SCAN response")
		}
		cursor = fmt.Sprint(arr[0])

		keyList, ok := arr[1].([]interface{})
		if !ok {
			return fmt.Errorf("invalid SCAN key list")
		}
		keys := make([]string, 0, len(keyList))
		for _, k := range keyList {
			key, ok := k.(string)
			if !ok {
				return fmt.Errorf("invalid SCAN key")
			}
			keys = append(keys, key)
		}
		if len(keys) > 0 {
			if _, err := v.client.Del(ctx, keys); err != nil {
				return fmt.Errorf("delete collection keys: %w", err)
			}
		}
		if cursor == "0" {
			return nil
		}
	}
}
