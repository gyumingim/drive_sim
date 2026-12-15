# Student r1 failure root-cause analysis

created 2026-12-09 17:03:19 · ckpt data/student_r1.pt · seeds from data/eval_r1.json

Method: deterministic replay of the student; at every step the expert plan is queried from the student's actual state; counterfactual input edits; training-data coverage (60k samples of train.npz).

| seed | route | failure | primary cause | status |
|---|---|---|---|---|
| 100000 | R | red + off_route | late/weak braking, then lateral drift | confirmed (numbers) |
| 100009 | L | red + timeout | stuck WAIT (speed inertia) + stop-line creep | confirmed |
| 100053 | L | collision (oncoming, in box) | wrong GO at line, then stuck WAIT in box | confirmed |
| 100056 | L | collision (oncoming straight, both green) | marginal gap vs accelerating oncoming queue | partly guess |
| 100058 | L | timeout | stuck WAIT (speed inertia) | confirmed |
| 100064 | S | timeout | over-yield to pedestrians on exit + speed inertia | confirmed |
| 100072 | L | timeout | stuck WAIT (speed inertia) | confirmed |
| 100077 | L | collision (oncoming straight, both green) | wrong GO at line (gap) | confirmed |
| 100078 | R | red (completed) | stop-line creep | confirmed |
| 100079 | R | timeout | stuck WAIT in box (cause unclear) | guess |
| 100088 | L | timeout | stuck WAIT (speed inertia) | confirmed |
| 100090 | S | red (+expert-like slow) | stop-line creep | confirmed |
| 100094 | L | timeout | stuck WAIT (speed inertia) | confirmed |

## Cause totals (primary)

- stuck WAIT / speed inertia (timeouts, 1 collision): 8
- stop-line creep on red: 3
- wrong GO at permissive left (collision): 3
- late braking + lateral drift: 1
- unexplained stuck: 1
- pedestrian over-yield (with inertia): 1

## Hypotheses

- **H1 mode averaging**: NOT supported (confirmed against): of 5536 frames with a clear expert decision (<2 m or >10 m plan), student plan was in-between (3-8 m) in 83 but in the OPPOSITE mode in 1416. Decisions are confident and sometimes wrong, not averaged.
- **H2 compounding / distribution shift**: Partly. Lateral drift caused 1 failure (100000, 3.48 m vs train p99 0.41 m). Pocket entry offsets of 0.62-0.93 m in 3 left-turn seeds exceed train p99 (contribution not proven). The bigger shift is in the go/wait state: in train.npz, stopped-in-box samples are labelled go only 1.8% (n=935/60k), left-turn-waiting-at-line-on-green go 8.0% (n=3479/60k).
- **H3 borderline stop-line reds**: Confirmed: 3 of 4 red violations are 0.02-0.06 m/s creeps with 107-124 cm overshoot (threshold 100 cm). Red-light rest position on seeds 100000-39: expert always +0.50 m before line (n=143); student mean +0.24 m, p10 -0.92 m, min -1.10 m, 35% of rests past the line (n=75).
- **Speed-inertia (copycat) shortcut**: Confirmed: in 265 sampled stuck frames (student stopped, plan <3 m, expert-from-state >6 m), setting only the ego speed input to 2 m/s flips the plan to go in 219 (83%); removing oncoming cars 0, removing peds 35 (all in 100064), removing all cars 26.
- **Token issues**: Route lane chunks dropped by the 32-nearest cut were always >=24 m away (not causal). Signal/own-light token uses the same route_color mapping as the sim (by construction). Perception range IS an issue: cars beyond 60 m are not observed, but the expert yields to oncoming cars up to ~60 m before THEIR stop line (~85 m from ego); in 100053 the car that made the expert yield was 62-69 m away and invisible.

## Most promising fixes (not applied)

1. DAgger on student-visited states (expert labels are already available from the student state; 265+ stuck frames and the wrong-GO frames are exactly the missing data) and/or upweight go-onset samples (stopped & label go: 1.8%). Optionally add ego-speed dropout/noise to break the speed shortcut.
2. Stop-line precision: a controller deadband (plan length < ~0.5 m over 4 s -> hold brake) would stop the 0.02-0.06 m/s creep behind 3/4 red violations; alternatively weight near-stop samples / first waypoints in the loss.
3. Match the student observation range to the expert gap rule (car radius 60 m -> ~90 m, keep 16+ cars) so permissive-left gap decisions are observable; the 2 remaining wrong-GO cases are marginal gaps with an accelerating queue where even the expert flips within 0.6 s (consider a smoother/hysteretic expert gap rule).

## Evidence per seed

- 100000 (R): light turned red at 20.3 m / 7.3 m/s (needs 1.3 m/s2); student plan 1.35 m longer than expert-from-state on avg over last 3 s; crawled over line+1 m; then |lat| reached 3.48 m in the right turn (train p99 0.41 m, max 2.6 m)
- 100009 (L): 145 stuck frames (longest 9.5 s) where expert-from-state would go; v->2 m/s flips 29/29 sampled frames to go; at light change front was already 0.52 m past the line, then crept to 112 cm at 0.02 m/s
- 100053 (L): 11/15 frames before crossing the line: expert says wait (<3 m), student go (>6 m); the oncoming car that made the expert yield was 62-69 m away and NOT in the student input (60 m cut-off); then stopped in box 19 s with expert-from-state plan 16.5 m; v->2 flips 39/39
- 100056 (L): expert itself flips busy False->True within 0.6 s (oncoming ETA 16.4 s -> 4.7 s while accelerating from 0.4 to 1.6 m/s); only 3/15 rush frames; student 0.72-0.93 m off pocket centre toward through lane (beyond train p99 0.41 m) - contribution unproven
- 100058 (L): 192 stuck frames (longest 12.5 s) at line/box on green; v->2 flips 38/38; removing oncoming 0/38; removing all cars 19/38
- 100064 (S): 214 stuck frames (longest 18.7 s) on exit leg with peds near in 209; removing peds flips 35/42, v->2 flips 42/42; expert-from-state would go
- 100072 (L): 65 stuck frames (longest 5.1 s) at line on green/yellow; v->2 flips 13/13
- 100077 (L): 10/15 frames before crossing: expert wait (busy, oncoming ETA 2.5-5.3 s, visible) vs student go 17-20 m
- 100078 (R): rested 0.22 m before line, crept to 107 cm past it at 0.02 m/s over ~20 s; expert-from-state holds (plan <1 m)
- 100079 (R): 280 stuck frames (longest 28 s) in box with peds near in 236; v->2 flips only 10/56; removing peds or cars flips 0 - not explained by tested inputs
- 100088 (L): 194 stuck frames (longest 11.8 s) at line/box on green, no peds; v->2 flips 38/38; removing oncoming 0/38
- 100090 (S): at light change front already 0.99 m past the line (1 cm from threshold); crept to 124 cm at 0.06 m/s; expert-from-state holds
- 100094 (L): 50 stuck frames (longest 5 s) at line on green; v->2 flips 10/10
