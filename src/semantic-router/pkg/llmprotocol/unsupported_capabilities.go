package llmprotocol

import (
	"fmt"
	"slices"
	"strings"
)

// declarableUnsupported are the capabilities a model may list in
// unsupported_capabilities: the optional sampling controls and request options
// the Router then leaves out, and the developer role, whose messages it then
// sends as system messages.
func declarableUnsupported() []Capability {
	var capabilities []Capability
	for _, option := range slices.Concat(optionalSamplingControls, optionalRequestOptions) {
		capabilities = append(capabilities, option.capability)
	}
	return append(capabilities, CapabilityDeveloperRole)
}

// UnsupportedCapabilityNames lists the capabilities a model may declare it
// lacks.
func UnsupportedCapabilityNames() []string {
	declarable := declarableUnsupported()
	names := make([]string, 0, len(declarable))
	for _, capability := range declarable {
		names = append(names, Capabilities(capability).Names()...)
	}
	return names
}

// ParseUnsupportedCapabilities reads the capabilities a model declares it
// lacks. Only the names UnsupportedCapabilityNames lists are accepted.
func ParseUnsupportedCapabilities(names []string) (CapabilitySet, error) {
	allowed := UnsupportedCapabilityNames()
	var set CapabilitySet
	for _, name := range names {
		if !slices.Contains(allowed, name) {
			return CapabilitySet{}, fmt.Errorf("%q cannot be declared unsupported, use one of: %s", name, strings.Join(allowed, ", "))
		}
		parsed, err := ParseCapabilities([]string{name})
		if err != nil {
			return CapabilitySet{}, err
		}
		set.bits |= parsed.bits
	}
	return set, nil
}
