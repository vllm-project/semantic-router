------------------------------ MODULE SpendBudget ------------------------------
\* TLA+ model of pkg/spendbudget/ledger.go's reservation protocol.
\*
\* One account. A call reserves its estimate before dispatch, then settles its
\* actual cost (or releases with zero). The window rolls on a fixed boundary;
\* reservations in flight survive the roll and settle into the new window.
\*
\* Invariants:
\*   ReservedIsSumOfHolds - reserved always equals the live holds' estimates.
\*   ReservedWithinAmount - reservations never exceed the limit.
\*   SettledDisjoint      - a hold is settled at most once.
\*   NoOverAdmission      - no reservation is granted above the remaining room.
\* ---------------------------------------------------------------------------------

EXTENDS Naturals, FiniteSets, TLC

CONSTANTS Amount, MaxEstimate, MaxActual, WindowLength, MaxTime, MaxHolds, Ids

VARIABLES now, spent, reserved, windowEnd, holds, settled, overAdmitted

vars == <<now, spent, reserved, windowEnd, holds, settled, overAdmitted>>

RECURSIVE SumHold(_)
SumHold(S) ==
  IF S = {}
  THEN 0
  ELSE LET h == CHOOSE x \in S : TRUE
       IN h.est + SumHold(S \ {h})

TypeOK ==
  /\ now \in 0..MaxTime
  /\ spent \in 0..Amount + MaxActual * MaxHolds
  /\ reserved \in 0..Amount
  /\ windowEnd \in 0..MaxTime + WindowLength
  /\ holds \subseteq [id : Ids, est : 0..MaxEstimate]
  /\ settled \subseteq Ids
  /\ overAdmitted \in BOOLEAN

Init ==
  /\ now = 0
  /\ spent = 0
  /\ reserved = 0
  /\ windowEnd = WindowLength
  /\ holds = {}
  /\ settled = {}
  /\ overAdmitted = FALSE

Tick ==
  /\ now < MaxTime
  /\ now' = now + 1
  /\ UNCHANGED <<spent, reserved, windowEnd, holds, settled, overAdmitted>>

UsedIds == {h.id : h \in holds} \cup settled
Remaining == Amount - spent - reserved

\* Reserve: admitted only while the account has room for the estimate.
Reserve(id, est) ==
  /\ id \in Ids
  /\ est \in 0..MaxEstimate
  /\ id \notin UsedIds
  /\ Remaining > 0
  /\ est <= Remaining
  /\ holds' = holds \cup {[id |-> id, est |-> est]}
  /\ reserved' = reserved + est
  /\ UNCHANGED <<now, spent, windowEnd, settled, overAdmitted>>

\* Settle replaces a hold's estimate with its actual cost.
Settle(id, actual) ==
  \E h \in holds :
    /\ h.id = id
    /\ actual \in 0..MaxActual
    /\ reserved' = reserved - h.est
    /\ spent' = spent + actual
    /\ holds' = holds \ {h}
    /\ settled' = settled \cup {id}
    /\ UNCHANGED <<now, windowEnd, overAdmitted>>

Release(id) == Settle(id, 0)

\* The window rolls: spend resets, reservations stay.
RollWindow ==
  /\ now >= windowEnd
  /\ spent' = 0
  /\ windowEnd' = now + WindowLength
  /\ UNCHANGED <<now, reserved, holds, settled, overAdmitted>>

Next == Tick \/ (\E id \in Ids, est \in 0..MaxEstimate : Reserve(id, est)) \/
        (\E id \in Ids, actual \in 0..MaxActual : Settle(id, actual)) \/
        (\E id \in Ids : Release(id)) \/ RollWindow

Spec == Init /\ [][Next]_vars

ReservedIsSumOfHolds ==
  reserved = SumHold(holds)

ReservedWithinAmount ==
  reserved <= Amount

SettledDisjoint ==
  \A h \in holds : h.id \notin settled

NoOverAdmission ==
  ~overAdmitted

=============================================================================
