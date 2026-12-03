package routing

// ResponseStartSession is a Session that knows how its planned call's
// streamed answer starts. The engine attaches ResponseStarted to Call.Started,
// so the call's first-byte timeout lasts until the answer starts rather than
// until its first byte.
type ResponseStartSession interface {
	Session
	ResponseStarted() func(head []byte) bool
}
