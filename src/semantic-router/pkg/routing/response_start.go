package routing

import "time"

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

// ResponseStartDeadlineSession is a Session that bounds how long the gateway
// waits for the planned call's response to commit, across retries.
type ResponseStartDeadlineSession interface {
	Session
	ResponseStartDeadline() time.Time
}
