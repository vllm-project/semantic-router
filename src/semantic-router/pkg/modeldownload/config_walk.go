package modeldownload

import (
	"reflect"
	"strings"
	"sync"
)

// The artifact walkers (ExtractModelPaths and ExtractRequiredFilesByModel)
// read string fields by name, through exported struct fields, pointers,
// slices, arrays and map values, and never look inside an interface. Whether
// a subtree can hold a field they read is therefore a property of its type,
// so they skip every subtree whose type cannot: a large document's recipes
// and decisions hold none, and every reload walks the document once per
// routing scope.

// fieldPlan is one exported field of a struct type, as the walkers read it.
type fieldPlan struct {
	index int
	// modelPath and mappingPath mark the string fields the walkers record.
	modelPath, mappingPath bool
	// descend is whether the field's type can hold such a field.
	descend bool
}

var (
	structPlans    sync.Map // reflect.Type -> []fieldPlan
	artifactFields sync.Map // reflect.Type -> bool
)

func isMappingPathField(fieldName string) bool {
	return strings.HasSuffix(fieldName, "MappingPath")
}

// structPlan returns the exported fields of struct type t, in order.
func structPlan(t reflect.Type) []fieldPlan {
	if plan, ok := structPlans.Load(t); ok {
		return plan.([]fieldPlan)
	}
	plan := make([]fieldPlan, 0, t.NumField())
	for i := 0; i < t.NumField(); i++ {
		field := t.Field(i)
		if !field.IsExported() {
			continue
		}
		isString := field.Type.Kind() == reflect.String
		plan = append(plan, fieldPlan{
			index:       i,
			modelPath:   isString && isModelPathField(field.Name),
			mappingPath: isString && isMappingPathField(field.Name),
			descend:     holdsArtifactField(field.Type),
		})
	}
	structPlans.Store(t, plan)
	return plan
}

// holdsArtifactField reports whether a value of type t can hold a field the
// walkers record.
func holdsArtifactField(t reflect.Type) bool {
	if holds, ok := artifactFields.Load(t); ok {
		return holds.(bool)
	}
	return computeHoldsArtifactField(t, map[reflect.Type]bool{})
}

func computeHoldsArtifactField(t reflect.Type, visiting map[reflect.Type]bool) bool {
	if holds, ok := artifactFields.Load(t); ok {
		return holds.(bool)
	}
	// A type that contains itself is assumed to hold one, so a walk never
	// skips a subtree it would have read.
	if visiting[t] {
		return true
	}
	visiting[t] = true
	defer delete(visiting, t)
	holds := false
	switch t.Kind() {
	case reflect.Pointer, reflect.Slice, reflect.Array, reflect.Map:
		holds = computeHoldsArtifactField(t.Elem(), visiting)
	case reflect.Struct:
		for i := 0; i < t.NumField() && !holds; i++ {
			field := t.Field(i)
			if !field.IsExported() {
				continue
			}
			if field.Type.Kind() == reflect.String && (isModelPathField(field.Name) || isMappingPathField(field.Name)) {
				holds = true
				continue
			}
			holds = computeHoldsArtifactField(field.Type, visiting)
		}
	}
	artifactFields.Store(t, holds)
	return holds
}
