package systemonecodec

import (
	"cmp"
	"encoding/base64"
	"errors"
	"fmt"
	"net/http"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemoneprotocol"
)

// mediaCodes are the public codes of the image and video refusals that the
// public API names apart from invalid_request: media that is not a data URL of
// a format the model reads is unsupported_media_type, and media whose data does
// not decode is invalid_media. Every other media reason (a size, pixel,
// aspect-ratio, duration or video-token limit, or a model that reads no images)
// stays invalid_request.
var mediaCodes = map[string]string{
	"image_format":    "unsupported_media_type",
	"video_format":    "unsupported_media_type",
	"image_malformed": "invalid_media",
	"video_malformed": "invalid_media",
}

// PublicCode is the public code of a request-level refusal with code and
// reason: the mediaCodes code of an invalid_request refusal for one of those
// reasons, else code. The refusal keeps its status (400) and its reason.
func PublicCode(code, reason string) string {
	if media, ok := mediaCodes[reason]; ok && code == "invalid_request" {
		return media
	}
	return code
}

// mediaProblem refuses an image or video a codec cannot carry as a runtime's
// refusal reads: unsupported_media_type with reason image_format or
// video_format.
func mediaProblem(kind, detail string) *systemoneprotocol.Problem {
	return &systemoneprotocol.Problem{
		Status: http.StatusBadRequest, Kind: systemoneprotocol.ProblemRejected,
		Code: PublicCode("invalid_request", kind+"_format"), Reason: kind + "_format", Detail: detail,
	}
}

// mediaPlaceholder names the n-th image or video of a request in its state.
// The brackets keep it from occurring in ordinary text.
func mediaPlaceholder(kind string, n int) string {
	return "⟦vsr-" + kind + "-" + strconv.Itoa(n) + "⟧"
}

// mediaOf reads a request's images and videos members, data URL lists.
func mediaOf(extensions []systemoneprotocol.Member) ([]string, []string, error) {
	var images, videos []string
	for _, member := range extensions {
		if member.Key != "images" && member.Key != "videos" {
			continue
		}
		for index, item := range member.Value.Items() {
			url, ok := item.Text()
			if !ok {
				return nil, nil, mediaProblem(strings.TrimSuffix(member.Key, "s"), fmt.Sprintf("%s[%d] is not a data URL", member.Key, index))
			}
			if member.Key == "images" {
				images = append(images, url)
			} else {
				videos = append(videos, url)
			}
		}
	}
	return images, videos, nil
}

// placeMedia puts a request's images, then its videos, in front of its state
// as assets: the state becomes [placeholders..., state], which a vllm-sr
// server reads as media in front of the state (UnplaceMedia), as vllm-sr/4.0
// read its images and videos. The placeholders do not collide with the
// request's own assets.
func placeMedia(state systemoneprotocol.Value, images, videos []string, existing []systemoneprotocol.Member) (systemoneprotocol.Value, []systemoneprotocol.Member, error) {
	assets := append([]systemoneprotocol.Member{}, existing...)
	if len(images)+len(videos) == 0 {
		return state, assets, nil
	}
	taken := make(map[string]bool, len(existing))
	for _, asset := range existing {
		taken[asset.Key] = true
	}
	placeholders := make([]systemoneprotocol.Value, 0, len(images)+len(videos)+1)
	add := func(kind string, urls []string, decode func(string) (systemoneprotocol.Value, error)) error {
		for index, url := range urls {
			asset, err := decode(url)
			if err != nil {
				return mediaProblem(kind, fmt.Sprintf("%ss[%d]: %v", kind, index, err))
			}
			name := mediaPlaceholder(kind, index+1)
			for n := index + 2; taken[name]; n++ {
				name = mediaPlaceholder(kind, n)
			}
			taken[name] = true
			assets = append(assets, systemoneprotocol.Member{Key: name, Value: asset})
			placeholders = append(placeholders, systemoneprotocol.String(name))
		}
		return nil
	}
	if err := add("image", images, imageAsset); err != nil {
		return systemoneprotocol.Value{}, nil, err
	}
	if err := add("video", videos, videoAsset); err != nil {
		return systemoneprotocol.Value{}, nil, err
	}
	return systemoneprotocol.Array(append(placeholders, state)...), assets, nil
}

// UnplaceMedia reads media placed in front of a state, as a vllm-sr/5.0
// server reads a request: a state that is an array of the placeholders of
// image assets, then of video assets, then exactly one other item has that
// item as its state, and the images and videos (as data URLs) in front of
// it. The other assets, a PDF among them, stay where their placeholders are,
// and so does an image whose placeholder that item or a question uses again,
// which is one more use of it there (a video's is text there, see
// leaveVideosAsText). ok is false for any other state, which keeps every
// asset. Placeholders a model runtime would refuse are an error.
func UnplaceMedia(state systemoneprotocol.Value, questions []systemoneprotocol.NamedQuestion, assets []systemoneprotocol.Member) (systemoneprotocol.Value, []string, []string, []systemoneprotocol.Member, bool, error) {
	items := state.Items()
	if state.Kind() != systemoneprotocol.KindArray || len(items) < 2 {
		return state, nil, nil, assets, false, nil
	}
	byName := make(map[string]systemoneprotocol.Value, len(assets))
	for _, asset := range assets {
		byName[asset.Key] = asset.Value
	}
	var images, videos []string
	used := map[string]bool{}
	lead := 0
	for ; lead < len(items)-1; lead++ {
		name, isText := items[lead].Text()
		asset, isAsset := byName[name]
		if !isText || !isAsset || used[name] {
			break
		}
		kind := textOf(mustGet(asset, "type"))
		if kind == "" {
			kind = "image"
		}
		if (kind != "image" && kind != "video") || (kind == "image" && len(videos) > 0) {
			break
		}
		url, err := assetDataURL(kind, asset)
		if err != nil {
			return state, nil, nil, assets, false, fmt.Errorf("asset %q: %w", name, err)
		}
		used[name] = true
		if kind == "video" {
			videos = append(videos, url)
		} else {
			images = append(images, url)
		}
	}
	if lead == 0 || lead != len(items)-1 {
		return state, nil, nil, assets, false, nil
	}
	if err := checkPlaceholders(assets); err != nil {
		return state, nil, nil, assets, false, err
	}
	again := placeholdersIn(items[lead], questions, assets)
	rest := make([]systemoneprotocol.Member, 0, len(assets))
	for _, asset := range assets {
		if !used[asset.Key] || (again[asset.Key] && textOf(mustGet(asset.Value, "type")) != "video") {
			rest = append(rest, asset)
		}
	}
	return items[lead], images, videos, rest, true, nil
}

// A model runtime refuses longer placeholders than these: one, and all of a
// request's together (MAX_REFERENCE_BYTES and MAX_REFERENCES_BYTES in its
// assets.py).
const (
	maxPlaceholderBytes  = 1024
	maxPlaceholdersBytes = 65536
)

// checkPlaceholders refuses the placeholders a model runtime refuses.
func checkPlaceholders(assets []systemoneprotocol.Member) error {
	total := 0
	for _, asset := range assets {
		if strings.TrimSpace(asset.Key) == "" || len(asset.Key) > maxPlaceholderBytes {
			return errors.New("assets: asset references are 1 to 1,024 bytes and not blank")
		}
		total += len(asset.Key)
	}
	if total > maxPlaceholdersBytes {
		return fmt.Errorf("assets: asset references take %d bytes together, over 65,536", total)
	}
	return nil
}

// placeholdersIn are the assets' placeholders used in the strings of a state
// and its questions.
func placeholdersIn(state systemoneprotocol.Value, questions []systemoneprotocol.NamedQuestion, assets []systemoneprotocol.Member) map[string]bool {
	placeholders := newPlaceholders(placeholdersOf(assets))
	used := map[string]bool{}
	writeStrings(state, questions, func(text string) string {
		return placeholders.replace(text, func(name string) string {
			used[name] = true
			return name
		})
	})
	return used
}

func placeholdersOf(assets []systemoneprotocol.Member) []string {
	names := make([]string, len(assets))
	for index, asset := range assets {
		names[index] = asset.Key
	}
	return names
}

// placeholders are found in a text as a model runtime finds them: from left to
// right, the longest one at each position. A request may have thousands, so
// they are not all tried there: the longest one a text starts with is the last
// one not after the text in order, or one that this one starts with, since all
// between it and the text start with it too.
type placeholders struct {
	names  []string   // in order
	starts [][]string // the names each one starts with, from the shortest to itself
}

func newPlaceholders(names []string) placeholders {
	p := placeholders{names: slices.Sorted(slices.Values(names))}
	for index, name := range p.names {
		p.starts = append(p.starts, append(slices.Clip(p.startsOf(name, index)), name))
	}
	return p
}

// startsOf are the names text starts with, from the shortest, when after is
// the number of names not after it.
func (p placeholders) startsOf(text string, after int) []string {
	if after == 0 {
		return nil
	}
	starts := p.starts[after-1]
	return starts[:sort.Search(len(starts), func(index int) bool { return !strings.HasPrefix(text, starts[index]) })]
}

// replace is text with each placeholder in it as write returns it.
func (p placeholders) replace(text string, write func(string) string) string {
	var written strings.Builder
	done := 0
	for at := 0; at < len(text); {
		rest := text[at:]
		starts := p.startsOf(rest, sort.Search(len(p.names), func(index int) bool { return p.names[index] > rest }))
		if len(starts) == 0 {
			at++
			continue
		}
		name := starts[len(starts)-1]
		written.WriteString(text[done:at])
		written.WriteString(write(name))
		at += len(name)
		done = at
	}
	written.WriteString(text[done:])
	return written.String()
}

// bracketed finds what is written in the brackets of a placeholder of ours.
var bracketed = regexp.MustCompile("⟦[^⟦⟧]*⟧")

// leaveVideosAsText is the state, questions and assets of a request that uses
// the placeholders of videos, placed in front of it, as plain text. An asset's
// placeholder inside one of them (<photo> in <photo>-clip) would be read there
// as the asset, so the assets' placeholders are then written in brackets,
// which nothing else in the request is, wherever they are used.
func leaveVideosAsText(state systemoneprotocol.Value, questions []systemoneprotocol.NamedQuestion, assets []systemoneprotocol.Member, videos []systemoneprotocol.Value) (systemoneprotocol.Value, []systemoneprotocol.NamedQuestion, []systemoneprotocol.Member) {
	if len(assets) == 0 || len(videos) == 0 {
		return state, questions, assets
	}
	names := placeholdersOf(assets)
	every := slices.Clone(names)
	for _, video := range videos {
		every = append(every, textOf(video))
	}
	taken := map[string]bool{}
	writeStrings(state, questions, func(text string) string {
		for _, name := range bracketed.FindAllString(text, -1) {
			taken[name] = true
		}
		return text
	})
	apart := make(map[string]string, len(names))
	count := 1
	for _, placeholder := range names {
		runes := []rune(strings.NewReplacer("⟦", "", "⟧", "").Replace(placeholder))
		plain := string(runes[:min(len(runes), 64)])
		name := "⟦" + plain + "⟧"
		for taken[name] {
			count++
			name = "⟦" + plain + " " + strconv.Itoa(count) + "⟧"
		}
		taken[name] = true
		apart[placeholder] = name
	}
	written := func(names []string) (systemoneprotocol.Value, []systemoneprotocol.NamedQuestion) {
		placeholders := newPlaceholders(names)
		return writeStrings(state, questions, func(text string) string {
			return placeholders.replace(text, func(name string) string { return cmp.Or(apart[name], name) })
		})
	}
	newState, newQuestions := written(every)
	readState, readQuestions := written(names)
	if newState.Equal(readState) && slices.EqualFunc(newQuestions, readQuestions, func(a, b systemoneprotocol.NamedQuestion) bool {
		return a.Question.Instructions.Equal(b.Question.Instructions) && a.Question.Criteria.Equal(b.Question.Criteria)
	}) {
		return state, questions, assets
	}
	renamed := slices.Clone(assets)
	for index, asset := range renamed {
		renamed[index].Key = cmp.Or(apart[asset.Key], asset.Key)
	}
	return newState, newQuestions, renamed
}

// writeStrings is the state and the questions with each string an asset can be
// used in as write returns it.
func writeStrings(state systemoneprotocol.Value, questions []systemoneprotocol.NamedQuestion, write func(string) string) (systemoneprotocol.Value, []systemoneprotocol.NamedQuestion) {
	written := slices.Clone(questions)
	for index := range written {
		question := &written[index].Question
		question.Instructions = question.Instructions.MapStrings(write)
		question.Criteria = question.Criteria.MapStrings(write)
	}
	return state.MapStrings(write), written
}

// imageAsset is a base64 image data URL as a standard image asset; its format
// is given for PNG and JPEG and read from the bytes otherwise.
func imageAsset(url string) (systemoneprotocol.Value, error) {
	mime, data, err := splitDataURL(url)
	if err != nil {
		return systemoneprotocol.Value{}, err
	}
	asset := systemoneprotocol.Object(systemoneprotocol.Member{Key: "type", Value: systemoneprotocol.String("image")})
	switch mime {
	case "image/png":
		asset = asset.With("format", systemoneprotocol.String("png"))
	case "image/jpeg", "image/jpg":
		asset = asset.With("format", systemoneprotocol.String("jpeg"))
	case "image/webp":
	default:
		return systemoneprotocol.Value{}, fmt.Errorf("an image must be a PNG, JPEG or WebP data URL")
	}
	return asset.With("data_base64", systemoneprotocol.String(data)), nil
}

var videoFormats = []struct{ mime, format string }{
	{"video/mp4", "mp4"},
	{"video/webm", "webm"},
	{"video/quicktime", "mov"},
	{"video/x-matroska", "mkv"},
	{"video/mp2t", "ts"},
}

// videoAsset is a base64 video data URL as a vllm-sr/5.0 video asset.
func videoAsset(url string) (systemoneprotocol.Value, error) {
	mime, data, err := splitDataURL(url)
	if err != nil {
		return systemoneprotocol.Value{}, err
	}
	for _, known := range videoFormats {
		if known.mime == mime {
			return systemoneprotocol.Object(
				systemoneprotocol.Member{Key: "type", Value: systemoneprotocol.String("video")},
				systemoneprotocol.Member{Key: "format", Value: systemoneprotocol.String(known.format)},
				systemoneprotocol.Member{Key: "data_base64", Value: systemoneprotocol.String(data)},
			), nil
		}
	}
	return systemoneprotocol.Value{}, fmt.Errorf("a video must be an MP4, WebM, QuickTime, Matroska or MPEG-TS data URL")
}

// DecodesImage reports whether the codec reads this data URL as an image.
func DecodesImage(url string) bool {
	_, err := imageAsset(url)
	return err == nil
}

// DecodesVideo reports whether the codec reads this data URL as a video.
func DecodesVideo(url string) bool {
	_, err := videoAsset(url)
	return err == nil
}

// assetDataURL is an image or video asset as the data URL vllm-sr/4.0 and the
// internal form carry. An asset without a format has the one its bytes give.
func assetDataURL(kind string, asset systemoneprotocol.Value) (string, error) {
	data := textOf(mustGet(asset, "data_base64"))
	if data == "" {
		return "", fmt.Errorf("a placed medium needs its data_base64")
	}
	format := strings.ToLower(textOf(mustGet(asset, "format")))
	if kind == "video" {
		if format == "" {
			format = sniffVideo(data)
		}
		for _, known := range videoFormats {
			if known.format == format {
				return "data:" + known.mime + ";base64," + data, nil
			}
		}
		return "", fmt.Errorf("a video asset's format is mp4, webm, mov, mkv or ts")
	}
	switch format {
	case "png":
		return "data:image/png;base64," + data, nil
	case "jpg", "jpeg":
		return "data:image/jpeg;base64," + data, nil
	case "webp":
		return "data:image/webp;base64," + data, nil
	case "":
		return "data:" + sniffImage(data) + ";base64," + data, nil
	}
	return "", fmt.Errorf("an image asset's format is png, jpg, jpeg or webp")
}

// sniffImage is the MIME type the leading bytes of a base64 image give.
func sniffImage(data string) string {
	head := data
	if len(head) > 24 {
		head = head[:24]
	}
	raw, _ := base64.StdEncoding.DecodeString(head[:len(head)/4*4])
	switch {
	case len(raw) >= 8 && string(raw[:8]) == "\x89PNG\r\n\x1a\n":
		return "image/png"
	case len(raw) >= 3 && raw[0] == 0xFF && raw[1] == 0xD8 && raw[2] == 0xFF:
		return "image/jpeg"
	case len(raw) >= 12 && string(raw[:4]) == "RIFF" && string(raw[8:12]) == "WEBP":
		return "image/webp"
	}
	return "image/png"
}

// quickTimeAtoms are the atoms a QuickTime file without an ftyp atom starts with.
var quickTimeAtoms = map[string]bool{"moov": true, "mdat": true, "wide": true, "free": true, "skip": true, "pnot": true}

// sniffVideo is the format the leading bytes of a base64 video give, or ""
// for bytes no videoFormats container starts with. An MPEG transport stream
// is known by the sync byte that starts each 188-byte packet.
func sniffVideo(data string) string {
	head := data
	if len(head) > 256 {
		head = head[:256]
	}
	raw, _ := base64.StdEncoding.DecodeString(head[:len(head)/4*4])
	switch {
	case len(raw) >= 12 && string(raw[4:8]) == "ftyp":
		if string(raw[8:12]) == "qt  " {
			return "mov"
		}
		return "mp4"
	case len(raw) >= 8 && quickTimeAtoms[string(raw[4:8])]:
		return "mov"
	case len(raw) >= 4 && string(raw[:4]) == "\x1a\x45\xdf\xa3":
		if strings.Contains(string(raw), "webm") {
			return "webm"
		}
		return "mkv"
	case len(raw) > 188 && raw[0] == 0x47 && raw[188] == 0x47:
		return "ts"
	}
	return ""
}

func splitDataURL(url string) (string, string, error) {
	header, data, found := strings.Cut(url, ",")
	if !found || !strings.HasPrefix(header, "data:") || !strings.HasSuffix(header, ";base64") {
		return "", "", fmt.Errorf("a medium must be a base64 data URL")
	}
	return strings.ToLower(strings.TrimSuffix(strings.TrimPrefix(header, "data:"), ";base64")), data, nil
}
