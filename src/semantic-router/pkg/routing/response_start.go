package routing

import "io"

// ResponseStartSession is a Session that knows how its planned call's
// streamed answer starts. The engine attaches ResponseStarted to Call.Started,
// so the call's first-byte timeout lasts until the answer starts rather than
// until its first byte.
type ResponseStartSession interface {
	Session
	ResponseStarted() func(head []byte) bool
}

// ResponseRefusalSession is a Session that can tell its planned call's
// streamed answer was refused before any of it. The engine attaches
// ResponseRefusal to Call.Refusal, so the call's fallback can answer in
// place of such a stream; a nil function reads nothing.
type ResponseRefusalSession interface {
	Session
	ResponseRefusal() func(head []byte) (settled, refused bool)
}

// StreamedAnswer asks for an answer as a stream and makes of it the one that the backend
// would have sent whole.
type StreamedAnswer struct {
	// Ask is a request body with the answer asked for as a stream, nil for a body
	// that can't ask for one.
	Ask func(body []byte) []byte
	// Started is Call.Started for that stream.
	Started func(head []byte) bool
	// Read reads one such stream.
	Read func() AnswerReader
}

// AnswerReader takes a stream as it comes. Started reports the semantic start of the
// answer, using the same criterion as StreamedAnswer.Started. Ended reports that nothing of the answer is
// left to come. Whole is the status and the body of the answer, or of the backend's
// error, once the stream has ended.
type AnswerReader interface {
	io.Writer
	Started() bool
	Ended() bool
	Whole() (status int, body []byte, err error)
}

// StreamedAnswerSession is a Session whose planned call can ask for a whole answer as a
// stream. The engine attaches StreamedAnswer to Call.Streamed; nil leaves the call as it is.
type StreamedAnswerSession interface {
	Session
	StreamedAnswer() *StreamedAnswer
}
