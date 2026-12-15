# Cycle 1 judge verdict (2026-12-09, read-only check of night/eval/*.json + results.json)

## Verdict: KEEP r4 as current best student. n1 and n1c are not shown to be better (or worse).

Method: recomputed outcome per seed from eval/{expert,r3,r4,n1,n1c}.json with the same outcome() rule as night_eval.py;
paired discordant counts (McNemar, exact two-sided binomial p). All summary numbers in the brief and results.json reproduce exactly.

## Paired at-fault, persbig 1000 seeds (500000-500999)
| pair (a vs b) | only a | only b | both | p |
|---|---|---|---|---|
| r4 vs n1  | 4 | 5 | 10 | 1.00 |
| r4 vs n1c | 3 | 3 | 11 | 1.00 |
| n1c vs n1 | 3 | 4 | 11 | 1.00 |
| expert vs r4 | 4 | 11 | 3 | 0.118 |
| expert vs n1 | 2 | 10 | 5 | 0.039 |
| expert vs n1c | 2 | 9 | 5 | 0.065 |

Any failure (not ok), persbig: r4 vs n1 11/9 (p=0.82); r4 vs n1c 11/4 (p=0.12); n1c vs n1 2/7 (p=0.18).
pers300 at-fault: r4 vs n1 4/0 (p=0.125); r4 vs n1c 3/1 (p=0.63). Pooled pers+persbig at-fault: r4 vs n1 8/5 (p=0.58); r4 vs n1c 6/4 (p=0.75).
Non-personality sets pooled (400 seeds) at-fault: r4 vs n1 2/1; r4 vs n1c 2/2.

Noise: at-fault counts on 1000 seeds are 14/15/14 (r4/n1/n1c); 95% Wilson intervals about 0.8-2.5% each, fully overlapping.
One training run per model, so training-seed variance is unmeasured and likely larger than any difference seen.

## Why not n1 / n1c
- n1's pers300 gain (9 -> 5 at-fault, 4 vs 0 discordant) does not replicate on the 1000-seed set (4 vs 5). pers300 is also the set the RCA and recipe were built on, so it is the more optimistic of the two.
- Danger-heavy data shows no effect versus the control recipe (n1 vs n1c: 4 vs 3 discordant at-fault on 1000 seeds).
- n1c has the best nominal success on persbig (.904, 11 vs 4 discordant failures, p=0.12) but adds 1 at-fault on tee (seed 200004) and red-light runs on skew (200007) and narrow (200031), where r4 had none.
- n1 adds 1 red-light run on narrow (200033). Counts of 1 are noise-level, but they are not "no change".

## Claim check: "expert 0.7% vs r4 1.4% at-fault on 1000 seeds"
- Correct: expert 7/1000, r4 14/1000.
- r4's 14 at-fault seeds: 3 shared with expert (500490, 500634, 500882), 11 r4-only. On those 11 the expert is ok on 9 and times out on 2 (500088, 500160).
- Expert has 4 at-fault seeds that r4 does not share (r4: 3 unavoidable collisions, 1 ok).
- The gap is not significant on the 1000 set alone (11 vs 4, p=0.118). Pooled with pers300 it is (15 vs 4, p=0.019). Any-collision on 1000: 18 vs 7, p=0.043.
- So: about 79% of r4's at-fault seeds on the big set are student-only, unlike pers300 where 5 of 9 were shared.

## Brief statements that are wrong or overstated
1. "5/9 at-fault shared with expert" (pers300) is correct but does not generalize: on 1000 seeds only 3/14 are shared. "Fix the expert" (option B) would address a minority of r4's at-fault cases; most are imitation gap.
2. "original/5 held-out maps: n1 and n1c ~= r4 (no regression; tee n1c 1 at-fault)" omits the new red-light runs (n1: 1, n1c: 2). "No significant regression" is the supportable wording.
3. five50 line shows only success/at-fault; all three students go off-route on the same 4 seeds (400018, 400038, 400044, 400049; expert 0). That is the main student gap on that set, not at-fault collisions.
4. yjunc/five differences between r4, n1, n1c are 1 seed each (n=50); they carry no ranking information.
5. Brief gives pers300 n1 result (.017, equal to expert) without the caveat that the 1000-seed set shows no gain; read alone it overstates n1.

Nothing in the brief's numeric table is wrong.
