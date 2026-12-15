#!/bin/bash
# s6b: rounds 2-3 of s6 with the uns hold weight OFF (--stop_weight 1). Reason: s6_iter1 timeouts (41/100) were waits at
# unprotected-left YIELD lines (ctx s 56-58), and the hold rule (uns, -1<stopd<3, slow, label stays, sdone==0) also up-weights
# yield-line waiting x6 -> 'never go'. Stop-sign violations are now handled by the stop-done bit.
# s6 (night cycle 7, last): 'stop completed' bit in the ego token (scen.stop_done: ego history + map stop line), init s2.
# Weights: min(start x man, 8) x borrow x hold(x6 only when sdone == 0); all man samples weight 0 (--drop_old_man 99);
# old files without sdone: ambiguous stop-zone samples (uns/clo, -1<stopd<3, |v|<0.8, not turn-around) weight 0.
# Data: expert uns-only d0 (600 eps, made beforehand) + per round 1200 DAgger eps by the current policy.
# Batch: 50 % from the 2 newest files = latest DAgger + d0 (d0 is listed last). Gate every round (gate2.py vs s2_ref).
# Round 2 if it can start before 05:30; round 3 only if round 2 beat round 1 and it starts before 05:30.
# Usage: START=2 INIT=data/student_s6_iter1.pt bash run_s6b.sh  (rounds START..3; round START reuses data/s6_dSTART.npz if present)
set -e
cd "$(dirname "$0")"
P=${PROCS:-12}; T=${THREADS:-8}; INIT=${INIT:?}
R4D=../drive_sim/data; XD=../drive_sim_x/data; X5=../drive_sim_x5/data; X6=../drive_sim_x6/data
OLD="$R4D/r4_d0.npz,$R4D/r4_d1.npz,$R4D/r4_d2.npz,$XD/s1_d0.npz,$XD/s1_d1.npz,$XD/s1_d2.npz,$XD/s2_d0.npz,$XD/s2_d1.npz,$XD/s2_d2.npz,$XD/s3_d0.npz,$XD/s3_d1.npz,$XD/s3_d2.npz,$X5/s4_d0.npz,$X5/s4_d1.npz,$X5/s4_d2.npz,$X6/s5_d1.npz"
FAMS=uns,uns,uns,rot,obs,obs,clo,aly,sch
LOG=../drive_sim_x7/data/s6b_pipeline.txt
W="--borrow_weight 6 --man_weight 8 --recent 2 --recent_frac 0.5 --threads $T --drop_old_src obs --old_files 9 --drop_old_man 99 --w_cap 8 --man_cap 60 --stop_weight 1 --drop_ambig 1 --max_clo_share 40 --min_uns_share 10"
ts() { date +%T; }
st() { (cd ../drive_sim && python night/status.py set 7 "$1" "$2" "$LOG" "$3") || true; }
fail() { st "실패: $1" "--:--" "로그 확인"; echo "[$(ts)] FAILED at $1"; exit 1; }
score() { python -c "import json,sys; s=json.load(open('data/eval_s/$1.json',encoding='utf-8'))['sets']; print(sum(round(v['summary']['success']*v['summary']['n']) for k,v in s.items() if k.startswith('scen_')))"; }
for f in ${OLD//,/ } $INIT data/s6_d0.npz; do [ -f "$f" ] || fail "missing $f"; done
DAG=",data/s6_d1.npz"; POL=$INIT; PREV=$INIT; LAST=-1
for r in $(seq ${START:-2} 3); do
  now=$((10#$(date +%H%M)))
  if [ $r -gt ${START:-2} ] && [ $now -ge 505 ]; then echo "[$(ts)] round $r skipped (would not start training before 05:30)"; break; fi
  if [ $r -eq 3 ]; then s2r=$(score s6_iter2); s1r=$(score s6_iter1); [ "$s2r" -gt "$s1r" ] || { echo "[$(ts)] round 3 skipped (round 2 $s2r <= round 1 $s1r)"; break; }; fi
  st "s6 DAgger $r 수집" "$ETA" "1200 판, 운전 = $(basename $POL)"
  if [ -f data/s6_d$r.npz ]; then echo "[$(ts)] DAgger $r exists, reused"; else echo "[$(ts)] DAgger $r"; python gen_s.py --episodes 1200 --seed0 $((30000000 + 1000000 * r)) --map_frac 0.15 --fams $FAMS --policy $POL --procs $P --out data/s6_d$r.npz > data/s6_d${r}_log.txt 2>&1 || fail D$r; fi
  python -c "import json; d=json.load(open('data/s6_d${r}_info.json')); print('man share', round(100*d['man_samples']/d['samples'],1), '%')"
  DAG=$DAG,data/s6_d$r.npz
  [ $((10#$(date +%H%M))) -ge 530 ] && { echo "[$(ts)] no training after 05:30"; break; }
  st "s6 iter$r 학습 (~10 분)" "$ETA" "정지 완료 비트, 1500 steps"
  echo "[$(ts)] iter$r train"; python train_s.py --data $OLD$DAG,data/s6_d0.npz --out data/student_s6_iter$r.pt --init $PREV --lr 4e-4 --epochs 3 --max_steps 1500 --minutes 12 $W > data/s6_iter${r}_train.txt 2>&1 || { grep -E "ABORT" data/s6_iter${r}_train.txt; fail iter$r; }
  grep -E "share|cap|stop-hold|ambiguous|init|weight 0" data/s6_iter${r}_train.txt; tail -1 data/s6_iter${r}_train.txt | cut -c1-300
  st "s6 iter$r 관문 평가" "$ETA" "dev 900050 + uns 900000 + 고정 세트"
  bash gate_eval.sh s6_iter$r data/student_s6_iter$r.pt $P
  python gate2.py uns data/eval_s/s6_iter$r.json ../drive_sim_x6/data/eval_s/s2_ref.json | sed "s/^/[s6_iter$r] /"
  python turnsplit.py data/eval_s/s6_iter$r.json
  POL=data/student_s6_iter$r.pt; PREV=data/student_s6_iter$r.pt
done
st "s6 끝 (관문 판정)" "--:--" "drive_sim_x7/data/eval_s/s6_iter*.json"
echo "[$(ts)] PIPELINE DONE"
