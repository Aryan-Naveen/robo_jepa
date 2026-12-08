# Fresh1B/N256 branch confirmation

Completed **2/10** episodes. Incomplete cells are preliminary.

Our branch commit95949b2, frozen in an isolated checkout; seeds10–19, CoffeeMachine,5cm-below-top endpoints, left-to-right, std0.07, MSAA0, horizon2/eight actions, FP16+Sage. Ordinary CEM; no cascade/surrogate.

Michal reference numbers are user-reported; his actual run config remains unverified. Goal distances are interpreted as centimetres; planning and episode times as mean seconds per episode.

| Run | Success | Mean goal error | Mean planning | Mean episode |
|---|---:|---:|---:|---:|
| Michal (reported) |7/10|5.00cm|149s|244s|
| Our fresh run |1/2|17.56cm|127.0s|217.7s|

Previous reproducible runs on our branch scored8/10 in both passes,6.15cm mean goal error, 120–121s mean planning and207–208s mean episode time. One success difference in ten episodes does not establish a reliable quality difference; exact comparability requires matched task, seeds, rendering, checkpoint and hardware/load.

**Concurrent timing:** the user requested22M and1B in parallel on the same GPU. Times from overlapping episodes include contention and are not isolated performance measurements. The first1B episode completed before22M started.

22M/N256: **1/1** successful; mean goal error **3.49cm**, mean environment-target error **3.49cm**, planning **24.8s**, episode **101.5s**. Same task/planner config;22M checkpoint150k versus1B300k.
