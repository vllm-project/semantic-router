"""Self-evolution algorithms for the RSI long loop.

Everything here is pure with respect to I/O: algorithms receive evidence and a
replay backend through ``recipe_lab.rsi.ports`` and return Candidates. The
orchestrator never imports this package; wiring happens in ``registry``.
"""
