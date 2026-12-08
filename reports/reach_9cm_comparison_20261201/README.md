# Fixed9cm model comparison

The user requested a larger paired comparison at endpoints9cm below the
CoffeeMachine top. Both models use256 CEM candidates, initial action-search
std0.1m, std momentum0.3, MSAA0, horizon2 and eight executed actions. All other
geometry and planner settings remain those of the original left-to-right task.

The planned comparison is eight previously unused seeds20–27, with identical
scene metadata and goal images verified across models. Model order alternates
by seed. Every completed episode, including failures, is reported. Success is
final goal-image-pose distance ≤5cm; environment-target distance is also reported.

The9cm task was nominated after exploratory runs at std0.07. Those earlier
results are not pooled with this std0.1 comparison. This is an exploratory
comparison of released checkpoints:100M trained150k steps versus1B300k, so a
difference cannot be attributed solely to model capacity.

The original budget expires at21:18:14UTC (4:18:14PM Eastern). New pairs require
at least360 seconds remaining; any incomplete coverage is labeled explicitly.

See [live results](RESULTS.md), [paired outcomes](paired_outcomes.json), and
[summary data](summary.json). Raw commands, protocol, logs and episodes are in
`outputs/reach_9cm_comparison_20261201/`.
