#!/bin/bash
# d1 data generation (idempotent: existing npz skipped; exit codes checked). Usage: bash pipe_gen_d1.sh core|mc|pers|dis   (env P = procs)
# Expert = this code copy (rebased on e1) with e1's adopted flags from e1flags.env. Seeds: decisions.md section 2.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 STUCK_CUT=200
set -a; [ -f e1flags.env ] && . ./e1flags.env; set +a
P=${P:-10}; L=logs/pipe_gen_d1.txt
R2=../drive_sim_r2/data; POL=$R2/r2_s3.pt,$R2/r2_s4.pt,$R2/r2_s5.pt
FAMS=uns,uns,rot,obs,obs,clo,clo,clo,aly,sch
gen() {   # name, args...
  local n=$1; shift; local f=data/$n.npz
  if [ -f $f ]; then echo "[$(date +%T)] skip $f" >> $L; return 0; fi
  echo "[$(date +%T)] gen $f $*" >> $L
  python d1gen.py "$@" --procs $P --out $f > logs/gen_$n.txt 2>&1; local rc=$?
  if [ $rc -ne 0 ] || [ ! -f $f ]; then echo "[$(date +%T)] FAILED $f rc=$rc" >> $L; exit 1; fi
  echo "[$(date +%T)] done $f" >> $L
}
B=6000000000; M=10000000
case "$1" in
core)
  gen d1_scen_e --mode std --episodes 8000 --seed0 $((B + 0 * M)) --fams $FAMS --map_frac 0 --levels 0,0.5,1.0
  gen d1_scen_d --mode std --episodes 5000 --seed0 $((B + 1 * M)) --fams $FAMS --map_frac 0 --policy $POL
  gen d1_map_e  --mode std --episodes 3000 --seed0 $((B + 2 * M)) --fams uns --map_frac 1.0 --levels 0,0.5,1.0
  gen d1_map_d  --mode std --episodes 1500 --seed0 $((B + 3 * M)) --fams uns --map_frac 1.0 --policy $POL
  gen d1_uns_aw --mode std --episodes 800 --seed0 $((B + 4 * M)) --fams uns --map_frac 0 --policy $POL --flags '{"ALLWAY13": true}'
  gen d1_uns_wide --mode std --episodes 800 --seed0 $((B + 5 * M)) --fams uns --map_frac 0 --levels 0,0.5,1.0 --flags '{"UNS_WIDE12": true}'
  gen d1_h15    --mode std --episodes 800 --seed0 $((B + 6 * M)) --clo_far 1 --pert15 1 --levels 0 --policy $POL
  gen d1_obs_d  --mode std --episodes 1200 --seed0 $((B + 7 * M)) --fams obs --map_frac 0 --policy $POL ;;
mc)
  [ -f data/mine/mine_jobs.json ] || { echo "[$(date +%T)] scan mining" >> $L; python d1mine.py --students $R2/r2_s3.pt,$R2/r2_s4.pt,$R2/r2_s5.pt --names r2_s3,r2_s4,r2_s5 --out data/mine/mine_jobs.json --procs $P > logs/mine_scan.txt 2>&1 || { echo FAILED mine scan >> $L; exit 1; }; }
  gen d1_mine --mode mine --jobs data/mine/mine_jobs.json --variants 25 --policy $POL
  gen d1_cf   --mode cf --episodes 3000 --seed0 6200000000 --fams uns,uns,rot --ctrl_aw 0.4 --map_frac 0 --levels 0,0.5,1.0 ;;
pers)
  gen d1_pers_e --mode std --episodes 1200 --seed0 6300000000 --fams uns,uns,rot --map_frac 0 --levels 0,0.5,1.0 --pmix train
  gen d1_pers_d --mode std --episodes 800 --seed0 6310000000 --fams uns,uns,rot --map_frac 0 --policy $POL --pmix train ;;
dis)
  gen d1_dis_e --mode std --episodes 1000 --seed0 6700000000 --fams uns,uns,obs --map_frac 0 --levels 0,0.5,1.0 --dis 1
  gen d1_dis_d --mode std --episodes 600 --seed0 6710000000 --fams uns,uns,obs --map_frac 0 --policy $POL --dis 1 ;;
*) echo "usage: core|mc|pers|dis"; exit 2 ;;
esac
echo "[$(date +%T)] GEN $1 DONE" >> $L
