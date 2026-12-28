package mcp

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"math"
	"strconv"
	"strings"
)

// decodeToolArguments decodes a tool call's JSON arguments and keeps every
// number as the digits the caller sent. Decoding into float64 would round
// integers above 2^53.
func decodeToolArguments(arguments json.RawMessage) (map[string]interface{}, error) {
	if len(arguments) == 0 {
		return nil, nil
	}

	decoder := json.NewDecoder(bytes.NewReader(arguments))
	decoder.UseNumber()
	var args map[string]interface{}
	if err := decoder.Decode(&args); err != nil {
		return nil, err
	}
	// Unlike json.Unmarshal, a Decoder stops after the first value.
	if _, err := decoder.Token(); !errors.Is(err, io.EOF) {
		return nil, errors.New("unexpected data after tool arguments")
	}
	return args, nil
}

// coerceNumberArgument converts numeric strings to numbers. Digits are kept as
// written, because a float64 cannot hold every integer.
func coerceNumberArgument(value interface{}) interface{} {
	str, ok := value.(string)
	if !ok {
		return value
	}

	number, err := strconv.ParseFloat(str, 64)
	if err != nil || math.IsNaN(number) || math.IsInf(number, 0) {
		return value
	}
	if json.Valid([]byte(str)) {
		return json.Number(str)
	}
	// ParseFloat also accepts forms JSON does not, such as "+5" and ".5".
	return number
}

// coerceIntegerArgument is coerceNumberArgument for integer parameters. It also
// writes 5.0 and 5e0 as 5, because some servers decode only plain digits. Past
// 2^53 a float64 cannot hold every integer, so the caller's digits stay as sent.
func coerceIntegerArgument(value interface{}) interface{} {
	value = coerceNumberArgument(value)
	number, ok := value.(json.Number)
	if !ok || !strings.ContainsAny(number.String(), ".eE") {
		return value
	}
	if float, err := number.Float64(); err == nil && math.Abs(float) < 1<<53 {
		return float
	}
	return value
}
