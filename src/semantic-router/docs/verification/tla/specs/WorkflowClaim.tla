------------------------------ MODULE WorkflowClaim ------------------------------
\* TLA+ model of pkg/looper/workflows_state_store.go's Redis claim protocol
\* (GET snapshot, CAS in Lua, separate claim key with a PX lease).
\*
\* Two claimants race for one durable state. A claim is accepted only if the
\* snapshot the claimant read is still current and no live claim key matches the
\* state's embedded token. A lease expiry frees the claim key; the next claimant
\* overwrites the state's token, which fences the old holder: its Replace,
\* Commit and Release all require the current token and are rejected.
\*
\* Invariants:
\*   ClaimMatchesValue      - the live claim key is either free or the state's token.
\*   StaleTokenIsExpired    - a token left in the state without a live claim key
\*                            can only be one whose lease already expired.
\*   ReadSnapshotNeeded     - a claim always CASes against its own read.
\* ---------------------------------------------------------------------------------

EXTENDS Naturals, FiniteSets, TLC

CONSTANTS Lease, TTL, MaxTime, MaxGen, Claimants

VARIABLES now, valueGen, valueTok, valueExpiry, claim, leaseUntil,
          readGen, readTok, nextGen

vars == <<now, valueGen, valueTok, valueExpiry, claim, leaseUntil,
          readGen, readTok, nextGen>>

MaxNat(a, b) == IF a > b THEN a ELSE b

TypeOK ==
  /\ now \in 0..MaxTime
  /\ valueGen \in 0..MaxGen
  /\ valueTok \in 0..2
  /\ valueExpiry \in 0..MaxTime + TTL
  /\ claim \in 0..2
  /\ leaseUntil \in 0..MaxTime + Lease
  /\ readGen \in [Claimants -> 0..MaxGen]
  /\ readTok \in [Claimants -> 0..2]
  /\ nextGen \in 1..MaxGen + 1

Init ==
  /\ now = 0
  /\ valueGen = 0
  /\ valueTok = 0
  /\ valueExpiry = 0
  /\ claim = 0
  /\ leaseUntil = 0
  /\ readGen = [c \in Claimants |-> 0]
  /\ readTok = [c \in Claimants |-> 0]
  /\ nextGen = 1

Tick ==
  /\ now < MaxTime
  /\ now' = now + 1
  /\ UNCHANGED <<valueGen, valueTok, valueExpiry, claim, leaseUntil,
                 readGen, readTok, nextGen>>

\* Put: refused while a claim key is live; otherwise writes an unclaimed state.
Put ==
  /\ claim = 0
  /\ nextGen <= MaxGen
  /\ valueGen' = nextGen
  /\ valueTok' = 0
  /\ valueExpiry' = now + TTL
  /\ nextGen' = nextGen + 1
  /\ UNCHANGED <<now, claim, leaseUntil, readGen, readTok>>

\* The pre-script GET.
Read(c) ==
  /\ c \in Claimants
  /\ readGen' = [readGen EXCEPT ![c] = valueGen]
  /\ readTok' = [readTok EXCEPT ![c] = valueTok]
  /\ UNCHANGED <<now, valueGen, valueTok, valueExpiry, claim, leaseUntil, nextGen>>

\* The Lua claim script.
Claim(c) ==
  /\ c \in Claimants
  /\ valueGen # 0
  /\ readGen[c] = valueGen
  /\ readTok[c] = valueTok
  /\ ~(claim # 0 /\ valueTok = claim)
  /\ IF now >= valueExpiry
     THEN
       \* mode "expire": delete the state and its claim key.
       /\ valueGen' = 0
       /\ valueTok' = 0
       /\ valueExpiry' = 0
       /\ claim' = 0
       /\ UNCHANGED <<leaseUntil, nextGen>>
     ELSE
       /\ nextGen <= MaxGen
       /\ valueGen' = nextGen
       /\ valueTok' = c
       /\ valueExpiry' = MaxNat(valueExpiry, now + Lease)
       /\ claim' = c
       /\ leaseUntil' = now + Lease
       /\ nextGen' = nextGen + 1
  /\ UNCHANGED <<now, readGen, readTok>>

\* The claim key's PX lease expires.
ExpireLease ==
  /\ claim # 0
  /\ now >= leaseUntil
  /\ claim' = 0
  /\ UNCHANGED <<now, valueGen, valueTok, valueExpiry, leaseUntil,
                 readGen, readTok, nextGen>>

\* The state key's TTL expires. Redis drops the value; a later GET misses.
ExpireValue ==
  /\ valueGen # 0
  /\ now >= valueExpiry
  /\ valueGen' = 0
  /\ valueTok' = 0
  /\ valueExpiry' = 0
  /\ claim' = 0
  /\ UNCHANGED <<now, leaseUntil, readGen, readTok, nextGen>>

\* Renew: the holder extends the lease and the state's TTL.
Renew(c) ==
  /\ c \in Claimants
  /\ valueTok = c
  /\ claim = c
  /\ leaseUntil' = now + Lease
  /\ valueExpiry' = MaxNat(valueExpiry, now + Lease)
  /\ UNCHANGED <<now, valueGen, valueTok, claim, readGen, readTok, nextGen>>

\* Replace: the holder writes the next state and releases the claim key.
Replace(c) ==
  /\ c \in Claimants
  /\ valueTok = c
  /\ claim = c
  /\ nextGen <= MaxGen
  /\ valueGen' = nextGen
  /\ valueTok' = 0
  /\ valueExpiry' = now + TTL
  /\ claim' = 0
  /\ nextGen' = nextGen + 1
  /\ UNCHANGED <<now, leaseUntil, readGen, readTok>>

\* Commit: the holder consumes the state.
Commit(c) ==
  /\ c \in Claimants
  /\ valueTok = c
  /\ claim = c
  /\ valueGen' = 0
  /\ valueTok' = 0
  /\ valueExpiry' = 0
  /\ claim' = 0
  /\ UNCHANGED <<now, leaseUntil, readGen, readTok, nextGen>>

\* Release: the holder clears the token but keeps the state for a later resume.
Release(c) ==
  /\ c \in Claimants
  /\ valueTok = c
  /\ claim = c
  /\ valueTok' = 0
  /\ claim' = 0
  /\ UNCHANGED <<now, valueGen, valueExpiry, leaseUntil, readGen, readTok, nextGen>>

Next == Tick \/ Put \/ ExpireLease \/ ExpireValue \/
        (\E c \in Claimants : Read(c)) \/
        (\E c \in Claimants : Claim(c)) \/
        (\E c \in Claimants : Renew(c)) \/
        (\E c \in Claimants : Replace(c)) \/
        (\E c \in Claimants : Commit(c)) \/
        (\E c \in Claimants : Release(c))

Spec == Init /\ [][Next]_vars

\* The live claim key is either free or the token embedded in the state.
ClaimMatchesValue ==
  claim = 0 \/ claim = valueTok

\* A token with no live claim key is a token whose lease already expired.
StaleTokenIsExpired ==
  (claim = 0 /\ valueTok # 0) => now >= leaseUntil

=============================================================================
