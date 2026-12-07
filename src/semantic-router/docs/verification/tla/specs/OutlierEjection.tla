------------------------------ MODULE OutlierEjection ------------------------------
\* TLA+ model of pkg/upstream/outlier.go's consecutive-5xx ejection path.
\*
\* Envoy's max_ejection_percent is documented as "will eject at least one host
\* regardless of the value". The shipped ejectLocked checks only
\* 100*(ejected+1)/N > MaxEjectionPercent, so a cluster whose first ejection
\* would exceed the percentage (for example two endpoints with a 10% cap)
\* never ejects anyone: outlier detection is silently disabled.
\*
\* refusedEmpty records the exact defect: an ejection decision was refused
\* while no endpoint was ejected. That must never happen.
\*
\* FixAtLeastOne = FALSE models the shipped code; TRUE models the fix.
\* --------------------------------------------------------------------------------

EXTENDS Naturals, FiniteSets, TLC

CONSTANTS Endpoints,
          MaxEjectionPercent,
          Consecutive5xx,
          BaseEjectionTime,
          MaxEjectionTime,
          MaxTime,
          FixAtLeastOne

VARIABLES now, ejected, consecutive, lastEjection, backoff, refusedEmpty

vars == <<now, ejected, consecutive, lastEjection, backoff, refusedEmpty>>

MinNat(a, b) == IF a < b THEN a ELSE b
MaxNat(a, b) == IF a > b THEN a ELSE b

TypeOK ==
  /\ now \in 0..MaxTime
  /\ ejected \subseteq Endpoints
  /\ refusedEmpty \in BOOLEAN
  /\ \A e \in Endpoints : consecutive[e] \in 0..Consecutive5xx
  /\ \A e \in Endpoints : lastEjection[e] \in 0..MaxTime
  /\ \A e \in Endpoints : backoff[e] \in Nat

Init ==
  /\ now = 0
  /\ ejected = {}
  /\ refusedEmpty = FALSE
  /\ consecutive = [e \in Endpoints |-> 0]
  /\ lastEjection = [e \in Endpoints |-> 0]
  /\ backoff = [e \in Endpoints |-> 0]

Tick ==
  /\ now < MaxTime
  /\ now' = now + 1
  /\ UNCHANGED <<ejected, consecutive, lastEjection, backoff, refusedEmpty>>

\* ejectLocked's cap test, with the Envoy "at least one host" rule optional.
EjectionAllowed ==
  IF FixAtLeastOne /\ Cardinality(ejected) = 0
  THEN TRUE
  ELSE 100 * (Cardinality(ejected) + 1) <= MaxEjectionPercent * Cardinality(Endpoints)

\* observeLocked's consecutive-5xx branch. A result for an ejected endpoint is
\* ignored, as in the code. The consecutive counter resets whenever the
\* threshold is reached, whether or not the ejection was accepted.
ObserveFailure(e) ==
  /\ e \in Endpoints
  /\ e \notin ejected
  /\ consecutive[e] < Consecutive5xx
  /\ LET c == consecutive[e] + 1
         reached == c >= Consecutive5xx
         ejecting == reached /\ EjectionAllowed
     IN
       /\ consecutive' = [consecutive EXCEPT ![e] = IF reached THEN 0 ELSE c]
       /\ ejected' = IF ejecting THEN ejected \cup {e} ELSE ejected
       /\ refusedEmpty' = IF reached /\ ~ejecting
                          THEN refusedEmpty \/ (Cardinality(ejected) = 0)
                          ELSE refusedEmpty
       /\ lastEjection' = IF ejecting
                          THEN [lastEjection EXCEPT ![e] = now]
                          ELSE lastEjection
       /\ backoff' = IF ejecting
                     THEN [backoff EXCEPT ![e] = backoff[e] + 1]
                     ELSE backoff
       /\ now' = now

\* sweep's timed unejection. Back-off shrinking is not needed to expose the
\* cap bug, so one ejection expires at a time.
Uneject(e) ==
  /\ e \in ejected
  /\ now - lastEjection[e] >= MinNat(backoff[e] * BaseEjectionTime, MaxEjectionTime)
  /\ ejected' = ejected \ {e}
  /\ now' = now
  /\ UNCHANGED <<consecutive, lastEjection, backoff, refusedEmpty>>

Next == Tick \/ (\E e \in Endpoints : ObserveFailure(e)) \/ (\E e \in Endpoints : Uneject(e))

Spec == Init /\ [][Next]_vars

\* No endpoint may be left in rotation at the moment its threshold is reached
\* merely because the percentage cap is zero-host strict.
NeverRefuseWhenEmpty ==
  ~refusedEmpty

\* The percentage cap, with Envoy's at-least-one exception.
CapRespected ==
  Cardinality(ejected) <= MaxNat(1, (MaxEjectionPercent * Cardinality(Endpoints)) \div 100)

=============================================================================
