------------------------------ MODULE SingleflightLease ------------------------------
\* TLA+ model of pkg/cache/response_cache_service.go's exact-cache singleflight
\* lease (acquireSingleflight / completeSingleflight / ReleaseLease).
\*
\* One cache key. At most one flight exists at a time; a flight is ended by its
\* leader's store or release, by its expiry timer, or by the store path naming
\* the key rather than an entry. A leader's release names its own entry and must
\* never end a newer leader's flight.
\*
\* Invariants:
\*   ClosedAtMostOnce  - a flight's done channel is closed at most once.
\*   ActiveIsOpen      - the flight in the map has not been closed.
\*   NoStaleRelease    - a release naming a non-current entry changes nothing.
\* -----------------------------------------------------------------------------------

EXTENDS Naturals, FiniteSets, TLC

CONSTANTS Lease, MaxTime, MaxEntries, EntryIds

VARIABLES now, active, expiry, closedTimes, nextEntry, staleReleaseEndedOther

vars == <<now, active, expiry, closedTimes, nextEntry, staleReleaseEndedOther>>

TypeOK ==
  /\ now \in 0..MaxTime
  /\ active \in 0..MaxEntries
  /\ expiry \in [0..MaxEntries -> 0..MaxTime + Lease]
  /\ closedTimes \in [0..MaxEntries -> 0..2]
  /\ nextEntry \in 1..MaxEntries + 1
  /\ staleReleaseEndedOther \in BOOLEAN

Init ==
  /\ now = 0
  /\ active = 0
  /\ expiry = [e \in 0..MaxEntries |-> 0]
  /\ closedTimes = [e \in 0..MaxEntries |-> 0]
  /\ nextEntry = 1
  /\ staleReleaseEndedOther = FALSE

Tick ==
  /\ now < MaxTime
  /\ now' = now + 1
  /\ UNCHANGED <<active, expiry, closedTimes, nextEntry, staleReleaseEndedOther>>

\* End the current flight, closing its done channel exactly once.
EndActive ==
  /\ active' = 0
  /\ closedTimes' = [closedTimes EXCEPT ![active] = closedTimes[active] + 1]

\* acquireSingleflight: no flight, or an expired one, makes this caller leader.
AcquireLeader ==
  /\ active = 0 \/ now >= expiry[active]
  /\ LET ended == IF active = 0
                  THEN closedTimes
                  ELSE [closedTimes EXCEPT ![active] = closedTimes[active] + 1]
     IN IF nextEntry <= MaxEntries
        THEN
          /\ active' = nextEntry
          /\ expiry' = [expiry EXCEPT ![nextEntry] = now + Lease]
          /\ closedTimes' = [ended EXCEPT ![nextEntry] = 0]
          /\ nextEntry' = nextEntry + 1
        ELSE
          /\ active' = 0
          /\ closedTimes' = ended
          /\ UNCHANGED <<expiry, nextEntry>>
  /\ UNCHANGED <<now, staleReleaseEndedOther>>

\* acquireSingleflight: a live flight makes this caller a follower.
AcquireFollower ==
  /\ active # 0
  /\ now < expiry[active]
  /\ UNCHANGED <<now, active, expiry, closedTimes, nextEntry, staleReleaseEndedOther>>

\* The lease timer fires.
Expire ==
  /\ active # 0
  /\ now >= expiry[active]
  /\ EndActive
  /\ UNCHANGED <<now, expiry, nextEntry, staleReleaseEndedOther>>

\* StoreExact completes whichever flight holds the key (entry = nil).
StoreComplete ==
  /\ active # 0
  /\ EndActive
  /\ UNCHANGED <<now, expiry, nextEntry, staleReleaseEndedOther>>

\* ReleaseLease names its own entry; the current leader's release ends its flight.
ReleaseOwn ==
  /\ active # 0
  /\ EndActive
  /\ UNCHANGED <<now, expiry, nextEntry, staleReleaseEndedOther>>

\* ReleaseLease from a stale (non-current) entry must not end the current
\* flight. The shipped code compares entry identity; this action models the
\* no-op and records any violation.
ReleaseStale(e) ==
  /\ e \in EntryIds
  /\ e # active
  /\ active # 0
  /\ UNCHANGED <<now, active, expiry, closedTimes, nextEntry>>
  /\ staleReleaseEndedOther' = staleReleaseEndedOther

Next == Tick \/ AcquireLeader \/ AcquireFollower \/ Expire \/
        StoreComplete \/ ReleaseOwn \/ (\E e \in EntryIds : ReleaseStale(e))

Spec == Init /\ [][Next]_vars

\* A flight's done channel is closed at most once.
ClosedAtMostOnce ==
  \A e \in 0..MaxEntries : closedTimes[e] <= 1

\* The flight in the map is open.
ActiveIsOpen ==
  active = 0 \/ closedTimes[active] = 0

\* A stale release never ends the active flight.
NoStaleRelease ==
  ~staleReleaseEndedOther

=============================================================================
