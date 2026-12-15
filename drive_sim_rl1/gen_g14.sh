#!/bin/bash
# cyc14 arm G data: s10 DAgger + stop-line perturbations (PERT14), labels wps_fix11 (DUAL11). Fresh seeds 67.0M / 67.1M / 67.2M.
cd "$(dirname "$0")"
P=${PROCS:-12}
PERT14=1 DUAL11=1 python gen_s.py --episodes 360 --seed0 67000000 --map_frac 0 --fams clo --levels 0 --policy data/student_s10.pt --out data/g14_c.npz --procs $P > logs/gen_g14_c.txt 2>&1 || echo FAILED c
PERT14=1 DUAL11=1 python gen_s.py --episodes 120 --seed0 67100000 --map_frac 0 --fams uns --levels 0 --policy data/student_s10.pt --out data/g14_u.npz --procs $P > logs/gen_g14_u.txt 2>&1 || echo FAILED u
PERT14=1 DUAL11=1 ALLWAY13=1 python gen_s.py --episodes 120 --seed0 67200000 --map_frac 0 --fams uns --levels 0 --policy data/student_s10.pt --out data/g14_a.npz --procs $P > logs/gen_g14_a.txt 2>&1 || echo FAILED a
echo "[$(date +%T)] G14 GEN DONE"
