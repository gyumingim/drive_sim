#!/bin/bash
# cyc15 data H: clo far-variant DAgger + PERT15 (post-turn stop approach only), labels wps_fix11 (DUAL11). Fresh seeds 69.0M (s10) / 69.5M (c14f_s2).
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
P=${PROCS:-7}; N=${N:-400}
PERT15=1 CLO_FAR15=1 DUAL11=1 python gen_s.py --episodes $N --seed0 69000000 --map_frac 0 --fams clo --levels 0 --policy data/student_s10.pt --out data/h15_a.npz --procs $P > logs/gen_h15_a.txt 2>&1 || echo FAILED a &
PERT15=1 CLO_FAR15=1 DUAL11=1 python gen_s.py --episodes $N --seed0 69500000 --map_frac 0 --fams clo --levels 0 --policy data/c14f_s2.pt --out data/h15_b.npz --procs $P > logs/gen_h15_b.txt 2>&1 || echo FAILED b &
wait
python h15_stats.py data/h15_a.npz data/h15_b.npz > logs/h15_stats.txt
echo "[$(date +%T)] H15 GEN DONE"
