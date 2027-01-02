package extproc

import (
	"errors"
	"net/url"
	"slices"
	"strconv"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

// canonicalInputItemIDs makes cursors unique over the entire fresh read projection,
// before its order or page is chosen. The synthesized instructions item, if
// present, retains its established ID even when a stored input collides with it.
func canonicalInputItemIDs(items []responseapi.InputItem, responseID string, hasInstructions bool) {
	counts := make(map[string]int, len(items))
	for _, item := range items {
		if item.ID != "" {
			counts[item.ID]++
		}
	}
	for i := range items {
		id := items[i].ID
		if (hasInstructions && i == 0) || (id != "" && counts[id] == 1) {
			continue
		}
		// Reserve original IDs (including duplicates and replacement-looking
		// values) before allocating, so an obsolete ambiguous ID cannot acquire
		// a new meaning and a unique original cursor is never displaced.
		base := responseapi.ItemIDPrefix + "input_" + responseID + "_" + strconv.Itoa(i)
		candidate := base
		for suffix := 1; counts[candidate] != 0; suffix++ {
			candidate = base + "_" + strconv.Itoa(suffix)
		}
		counts[candidate] = 1
		items[i].ID = candidate
	}
}

// paginateInputItems selects a page from the response's own freshly built list.
// It runs only after the response has been found and authorized.
func paginateInputItems(items []responseapi.InputItem, rawQuery string) (responseapi.InputItemsListResponse, error) {
	query, err := url.ParseQuery(rawQuery)
	if err != nil {
		return responseapi.InputItemsListResponse{}, errors.New("invalid input_items query")
	}
	for _, name := range []string{"limit", "order", "after"} {
		if len(query[name]) > 1 {
			return responseapi.InputItemsListResponse{}, errors.New(name + " must be specified at most once")
		}
	}
	limit := 20
	if query.Has("limit") {
		limit, err = strconv.Atoi(query.Get("limit"))
		if err != nil || limit < 1 || limit > 100 {
			return responseapi.InputItemsListResponse{}, errors.New("limit must be an integer between 1 and 100")
		}
	}
	order := "desc"
	if query.Has("order") {
		order = query.Get("order")
	}
	switch order {
	case "desc":
		slices.Reverse(items)
	case "asc":
	default:
		return responseapi.InputItemsListResponse{}, errors.New("order must be asc or desc")
	}
	if query.Has("after") {
		cursor := query.Get("after")
		index := slices.IndexFunc(items, func(item responseapi.InputItem) bool { return item.ID == cursor })
		if cursor == "" || index < 0 {
			return responseapi.InputItemsListResponse{}, errors.New("after must name an input item in this response")
		}
		items = items[index+1:]
	}
	result := responseapi.InputItemsListResponse{
		Object:  "list",
		Data:    items[:min(limit, len(items))],
		HasMore: len(items) > limit,
	}
	if len(result.Data) == 0 {
		result.Data = []responseapi.InputItem{}
	} else {
		result.FirstID = result.Data[0].ID
		result.LastID = result.Data[len(result.Data)-1].ID
	}
	return result, nil
}
