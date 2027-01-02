package store

import (
	"context"
	"errors"
	"hash/fnv"
	"sync"
)

// recordLanes is how many groups a store splits its records into. Writes wait
// for each other only within a group.
const recordLanes = 64

func recordLane(id string) uint32 {
	hash := fnv.New32a()
	_, _ = hash.Write([]byte(id))
	return hash.Sum32() % recordLanes
}

// recordLocks keeps the updates of one record apart in a store that reads a
// record and writes it back whole, while updates of other records go on.
type recordLocks [recordLanes]sync.Mutex

func (l *recordLocks) lock(id string) (unlock func()) {
	lane := &l[recordLane(id)]
	lane.Lock()
	return lane.Unlock
}

// recordWriter runs the writes of a store with async_writes. A record's writes
// share a lane, which runs them in the order they arrive. A nil recordWriter
// runs each write on its caller.
type recordWriter struct {
	lanes   [recordLanes]chan asyncOp
	done    chan struct{}
	stopped sync.WaitGroup
}

func newRecordWriter(asyncWrites bool) *recordWriter {
	if !asyncWrites {
		return nil
	}
	w := &recordWriter{done: make(chan struct{})}
	for i := range w.lanes {
		lane := make(chan asyncOp, 16)
		w.lanes[i] = lane
		w.stopped.Go(func() { w.serve(lane) })
	}
	return w
}

func (w *recordWriter) serve(lane <-chan asyncOp) {
	for {
		select {
		case op := <-lane:
			op.err <- op.fn()
		case <-w.done:
			return
		}
	}
}

// run runs a write of the record id names and returns its result.
func (w *recordWriter) run(ctx context.Context, id string, fn func() error) error {
	if w == nil {
		return fn()
	}
	return runAsyncOp(ctx, w.lanes[recordLane(id)], fn)
}

// close stops the writer, then closes the store's client. Only a store whose
// lifecycle has drained its writes calls it, so a lane can hold no more than
// writes whose callers' time has run out.
func (w *recordWriter) close(closeBackend func() error) error {
	if w == nil {
		return closeBackend()
	}
	ctx, cancel := context.WithTimeout(context.Background(), asyncStoreCloseTimeout)
	defer cancel()
	return w.closeContext(ctx, closeBackend)
}

func (w *recordWriter) closeContext(ctx context.Context, closeBackend func() error) error {
	close(w.done)
	stopErr := runBoundedBackendClose(ctx, func() error {
		w.stopped.Wait()
		return nil
	})
	return errors.Join(stopErr, runBoundedBackendClose(ctx, closeBackend))
}
