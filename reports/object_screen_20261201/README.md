# Obstacle-object exploratory screen

Status: finished; coverage limited by original budget.

Both models: N256, initial std0.07m, std momentum0.3, MSAA0, horizon2, eight actions. Endpoints5cm below object top, clearance3cm, left-to-right. Toaster distance band20–35cm; StandMixer20–45cm because its width makes the35cm cap infeasible. Success is final goal-image-pose error ≤5cm. Training steps differ:100M150k,1B300k.

| Object | Model | Seeds | Success | Mean goal error | Mean env-target error | Mean time |
|---|---|---|---:|---:|---:|---:|
| Toaster | 100m | 20 | 1/1 | 0.42cm | 4.28cm | 98.9s |
| Toaster | 1b | 20 | 1/1 | 0.74cm | 4.67cm | 203.8s |
| StandMixer | 100m | 20 | 0/1 | 34.49cm | 34.56cm | 109.4s |
| StandMixer | 1b | 20 | 1/1 | 1.51cm | 1.52cm | 196.5s |

One-seed screens cannot establish a reliable model advantage. No seed substitution or failure exclusion. If1B succeeds, the most promising object may receive seed21 as exploratory follow-up; a broader independent evaluation would still be needed.
