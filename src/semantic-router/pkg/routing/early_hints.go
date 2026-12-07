package routing

// EarlyHintsSession is a session that reports, once it has routed a request,
// the routing facts its response will carry, so a gateway can send them
// before the upstream call: a client that streams can show the route while
// the model is still thinking.
type EarlyHintsSession interface {
	Session
	EarlyHints() Header
}
