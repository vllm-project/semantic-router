// Package agentmatrix holds the two sides the Router stands between in the
// agent matrix (TestAgentMatrix in pkg/extproc): model providers that take a
// request only by the rules of their own API, and clients that read a reply
// only by the rules of theirs.
//
// Both know the wire formats from the providers' documentation and from errors
// their APIs really gave. They import nothing of the Router, so they cannot
// share one of its mistakes. Only tests import this package.
//
// A provider here differs from a real one in one way: it notes why it would
// refuse a request and answers it all the same, so that one run shows
// everything that is wrong with a session and not only the first thing.
package agentmatrix
