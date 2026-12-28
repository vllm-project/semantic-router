package mcp

import (
	"encoding/json"
	"math"
	"math/big"
	"strconv"
	"strings"
)

// maxSafeFloat64Int bounds the integers a float64 holds exactly.
const maxSafeFloat64Int = 1 << 53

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
	// ParseFloat also accepts forms JSON does not, such as "+5", "05" and ".5".
	// An integer among them is written as plain digits, exactly at any size.
	if integer, ok := new(big.Int).SetString(str, 10); ok {
		return json.Number(integer.String())
	}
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
	if float, err := number.Float64(); err == nil && math.Abs(float) < maxSafeFloat64Int {
		return float
	}
	return value
}
