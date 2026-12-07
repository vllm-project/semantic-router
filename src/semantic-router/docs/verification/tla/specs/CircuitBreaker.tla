------------------------------ MODULE CircuitBreaker ------------------------------
\* TLA+ model of pkg/fallback/circuit_breaker.go.
\*
\* One backend, one logical clock. An attempt is admitted by Allow and later
\* reports exactly one outcome (Success or Failure). The model keeps the code's
\* actual fields: consecutive failures, last failure time, last probe time and
\* the half-open admission counter.
\*
\* The interesting question is what a *late* outcome may do. RecordSuccess has
\* no admission token, so it cannot tell a fresh half-open probe from an
\* attempt that was admitted while the breaker was still closed and completed
\* after the breaker opened. The invariant ClosedImpliesProbe says a breaker
\* that has ever opened may only be Closed again in an epoch where at least one
\* probe was admitted.
\*
\* Set FixLateSuccess = FALSE to model the shipped code and see the violation.
\* Set FixLateSuccess = TRUE to model the fix (ignore a success that arrives
\* while Open) and see the invariant hold.
\* ---------------------------------------------------------------------------

EXTENDS Naturals, FiniteSets, TLC

CONSTANTS Threshold,        \* consecutive failures that open the breaker
          HalfOpenProbes,   \* concurrent probes admitted while half-open
          Cooldown,         \* logical ticks before open -> half-open
          MaxTime,          \* bound on logical time (keeps the state space finite)
          Ids,              \* finite set of attempt identities
          FixLateSuccess    \* TRUE models the proposed fix

VARIABLES now, cbState, fails, lastFailure, lastProbe, probes,
          inflight, openedEpoch, lastProbeEpoch

vars == <<now, cbState, fails, lastFailure, lastProbe, probes,
          inflight, openedEpoch, lastProbeEpoch>>

TypeOK ==
  /\ now \in 0..MaxTime
  /\ cbState \in {"closed", "open", "half_open"}
  /\ fails \in Nat
  /\ lastFailure \in 0..MaxTime
  /\ lastProbe \in 0..MaxTime
  /\ probes \in Nat
  /\ inflight \subseteq Ids
  /\ openedEpoch \in Nat
  /\ lastProbeEpoch \in Nat

Init ==
  /\ now = 0
  /\ cbState = "closed"
  /\ fails = 0
  /\ lastFailure = 0
  /\ lastProbe = 0
  /\ probes = 0
  /\ inflight = {}
  /\ openedEpoch = 0
  /\ lastProbeEpoch = 0

Tick ==
  /\ now < MaxTime
  /\ now' = now + 1
  /\ UNCHANGED <<cbState, fails, lastFailure, lastProbe, probes,
                 inflight, openedEpoch, lastProbeEpoch>>

\* Allow admits one attempt. The branches mirror Allow's switch exactly.
Admit ==
  \E id \in Ids :
    /\ id \notin inflight
    /\ \/ cbState = "closed"
          /\ inflight' = inflight \cup {id}
          /\ UNCHANGED <<cbState, fails, lastFailure, lastProbe, probes,
                         openedEpoch, lastProbeEpoch>>
       \/ cbState = "open" /\ now >= lastFailure + Cooldown
          /\ cbState' = "half_open"
          /\ probes' = 1
          /\ lastProbe' = now
          /\ lastProbeEpoch' = openedEpoch
          /\ inflight' = inflight \cup {id}
          /\ UNCHANGED <<fails, lastFailure, openedEpoch>>
       \/ cbState = "half_open" /\ now >= lastProbe + Cooldown
          /\ probes' = 1
          /\ lastProbe' = now
          /\ lastProbeEpoch' = openedEpoch
          /\ inflight' = inflight \cup {id}
          /\ UNCHANGED <<cbState, fails, lastFailure, openedEpoch>>
       \/ cbState = "half_open" /\ now < lastProbe + Cooldown
                              /\ probes < HalfOpenProbes
          /\ probes' = probes + 1
          /\ lastProbe' = now
          /\ lastProbeEpoch' = openedEpoch
          /\ inflight' = inflight \cup {id}
          /\ UNCHANGED <<cbState, fails, lastFailure, openedEpoch>>
    /\ now' = now

\* RecordSuccess as shipped: always restores Closed.
CloseSuccess(a) ==
  /\ cbState' = "closed"
  /\ fails' = 0
  /\ probes' = 0
  /\ lastProbe' = 0
  /\ inflight' = inflight \ {a}
  /\ UNCHANGED <<lastFailure, openedEpoch, lastProbeEpoch, now>>

\* The fix: while Open, no attempt admitted in the previous epoch may close it.
IgnoreSuccess(a) ==
  /\ inflight' = inflight \ {a}
  /\ UNCHANGED <<cbState, fails, lastFailure, lastProbe, probes,
                 openedEpoch, lastProbeEpoch, now>>

Success ==
  \E a \in inflight :
    IF cbState = "open" /\ FixLateSuccess
    THEN IgnoreSuccess(a)
    ELSE CloseSuccess(a)

\* RecordFailure. Opening starts a new epoch, so probes from the old epoch
\* cannot be mistaken for probes of the new one.
Failure ==
  \E a \in inflight :
    LET f == fails + 1
        opening == cbState = "half_open" \/ (cbState = "closed" /\ f >= Threshold)
    IN
      /\ fails' = f
      /\ lastFailure' = now
      /\ lastProbe' = 0
      /\ probes' = IF opening THEN 0 ELSE probes
      /\ cbState' = IF opening THEN "open" ELSE cbState
      /\ openedEpoch' = IF opening THEN openedEpoch + 1 ELSE openedEpoch
      /\ inflight' = inflight \ {a}
      /\ UNCHANGED <<lastProbeEpoch, now>>

Next == Tick \/ Admit \/ Success \/ Failure

Spec == Init /\ [][Next]_vars

\* A breaker that has ever opened may be Closed only if a probe was admitted
\* in the epoch that opened it.
ClosedImpliesProbe ==
  (cbState = "closed" /\ openedEpoch > 0) => (lastProbeEpoch = openedEpoch)

\* Allow never admits more concurrent half-open probes than configured.
ProbeBound == probes <= HalfOpenProbes

=============================================================================
