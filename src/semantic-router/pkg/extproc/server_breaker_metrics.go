package extproc

// SystemOneBreakerStates reads the current serving generation's custom System
// One circuit phases for the metrics scrape. It returns nil before a generation
// serves, so the gauge simply has no series while the Router warms.
func (s *Server) SystemOneBreakerStates() map[string]string {
	if s == nil {
		return nil
	}
	lease, err := s.Pin()
	if err != nil {
		return nil
	}
	defer lease.Release()
	signals := lease.Router.signalRuntime()
	if signals == nil || signals.systemOne == nil {
		return nil
	}
	return signals.systemOne.DecisionBreakerStates()
}
