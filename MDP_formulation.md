# Problem formulation (MDP / POMDP)

Because the compromise status is hidden, the problem is formally a **partially observable MDP (POMDP)**.
The DQN is trained directly on the observation vector, so in practice it treats the problem as an MDP over observations.

## 1. Overview
The agent defends five machines (PC1, PC2, PC3, PC4, Server) against an attacker who compromises machines from outside
and spreads between connected machines. At each of 50 steps the agent chooses one action. Objective: minimize security
damage while avoiding unnecessary action costs and loss of service.

Topology (bidirectional links): PC1-PC2, PC2-PC3, PC2-PC4, PC4-Server. The external gateway can attack only PC1 and PC3
directly, so the Server is reachable only via PC1/PC3 -> PC2 -> PC4 -> Server.

## 2. State (hidden)
Per host: compromised {0,1} (hidden), vulnerable {0,1}, block timer {0,1,2}, isolated {0,1}, alert level {0,.25,.5,.75,1}.
Plus: the attacker's active strategy and the time step t in {0..50}. A host's service is available iff it is not isolated.

## 3. Observation (26 values in [0,1])
Per host (PC1, PC2, PC3, PC4, Server): alert level, vulnerable, blocked, isolated, service available. Last value: t/50.
The compromised status and the attacker strategy are NOT observed.

## 4. Actions (16, discrete)
| ID | Meaning | Effect | Cost |
|---|---|---|---|
| 0 | Monitor | none | 0 |
| 1-5 | Block host | incoming connections blocked for 2 attack phases; service stays available | 1 |
| 6-10 | Patch host | removes the vulnerability (does not remove an existing compromise) | 2 |
| 11-15 | Isolate host | disconnected for the rest of the episode; service unavailable; cannot spread (stays compromised if it was) | 3 |

## 5. Dynamics (fixed order of one step)
1. Attacker strategy may change (switching mode).
2. Defender action is applied.
3. Alert levels decay by 0.25.
4. External attack: with probability `attack_rate` the attacker targets one gateway-exposed host (PC1 or PC3); success with
   probability p_ext if the host is vulnerable, not isolated, not blocked, not yet compromised.
5. Lateral movement: each host compromised at the START of the step (and not isolated) attacks one neighbor; success with
   probability p_lat under the same conditions. A host compromised this step cannot spread until the next step.
6. Detection: each newly compromised host raises an alert (level 1) with probability p_det; every other host raises a false-positive alert with probability 0.10.
7. Damage, availability and reward are computed.
8. Maintenance: block timers decrease; each non-vulnerable host becomes vulnerable again with probability 0.02.
9. Truncation at t = 50.

Initial state: nothing compromised, no alerts, no blocks/isolations; each host vulnerable with probability 0.7 (random per episode).

## 6. Reward
r_t = -(10 D_t + 2 C_t + 4 U_t), where D_t = damage (1 per compromised workstation, 3 for the compromised Server),
C_t = action cost (0/1/2/3), U_t = number of unavailable (isolated) machines. Rewards are non-positive; best return is 0.
Discount factor gamma = 0.99. For training only, rewards are divided by 100; all reported results use the raw reward.

## 7. Attacker strategies (assumptions, not measurements)
| Strategy | attack rate | p_ext | p_lat | p_det | targeting |
|---|---|---|---|---|---|
| baseline | 1.0 | 0.30 | 0.20 | 0.70 | random |
| noisy | 1.0 | 0.50 | 0.35 | 0.95 | random |
| stealthy | 0.6 | 0.25 | 0.15 | 0.25 | random |
| server hunter | 1.0 | 0.30 | 0.30 | 0.50 | toward the Server |

Modes: fixed, random per episode, switching (a different strategy every 15 steps). The strategy is not observed.

## 8. Termination and experimental levels
Fixed horizon of 50 steps; the episode ends by truncation (no terminal state). Levels: easy (defaults), medium (vulnerabilities
reappear with probability 0.20), hard (all hosts start vulnerable, reappearance 0.20, noisy attacker), switching (changing attacker).

## 9. Assumptions and limitations
- All probabilities are assumptions, not real-world data. The network is small, with one attack attempt and one defensive action per step.
- Compromise is permanent, so prevention is more valuable than detection; alerts have limited influence on simple policies.
- Isolation cannot be undone within an episode.
- Good performance here does not show that the agent would work in a real company.
