#!/bin/bash
# d1 RESUMABLE master pipeline (PHASE B+C). Re-run after a crash/reboot:  cd <S>/drive_sim_d1 && bash pipe_d1.sh
# Finished data / trainings / evals are skipped; a partial training resumes from data/<name>.pt.ckpt.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8; set -a; . ./e1flags.env; set +a
PY=/c/Users/a3162/AppData/Local/Programs/Python/Python312/python.exe   # CUDA torch
L=logs/pipe_d1.txt
fail() { python status.py failed "$1" ""; echo "[$(date +%T)] FAILED $1" >> $L; exit 1; }
if [ ! -f logs/status_loop.pid ] || ! kill -0 $(cat logs/status_loop.pid) 2>/dev/null; then nohup bash status_loop_d1.sh > /dev/null 2>&1 & echo $! > logs/status_loop.pid; fi
# ---- B: core data (pipe_b.sh also runs the distractor test + expert personality check in parallel; only core data gates training)
for f in d1_scen_e d1_scen_d d1_map_e d1_map_d d1_uns_aw d1_uns_wide d1_h15 d1_obs_d; do [ -f data/$f.npz ] || { P=12 bash pipe_gen_d1.sh core || fail "core data"; }; done
[ -f logs/shares_made0.txt ] || { python make_shares_d1.py --dis 0 > logs/shares_made0.txt 2>&1 || fail "shares"; }
# ---- C: CPU side (mc, pers data; then the distractor decision -> dis data if adopted -> final shares for +ALL) in background, then eval workers
( P=8 bash pipe_gen_d1.sh mc; echo "[$(date +%T)] gen mc rc=$?" >> $L
  P=8 bash pipe_gen_d1.sh pers; echo "[$(date +%T)] gen pers rc=$?" >> $L
  # distractor test: started by pipe_b.sh; if that run ended without a result (crash / resume), run it here
  while [ ! -f data/dis/dis_r2.json ]; do
    if grep -q "dis rc=" logs/pipe_b.txt 2>/dev/null || ! grep -q "" logs/pipe_b.txt 2>/dev/null; then
      python d1dis.py --students ../drive_sim_r2/data/r2_s3.pt,../drive_sim_r2/data/r2_s4.pt,../drive_sim_r2/data/r2_s5.pt --names r2_s3,r2_s4,r2_s5 --out data/dis/dis_r2.json --procs 6 > logs/dis_r2b.txt 2>&1 || { echo "[$(date +%T)] FAILED dis test" >> $L; break; }
    else sleep 60; fi
  done
  [ -f data/dis/decision.json ] || python d1dis_decide.py > logs/dis_decide.txt 2>&1 || echo "[$(date +%T)] FAILED dis decision" >> $L
  DIS=$(python -c "import json;print(int(json.load(open('data/dis/decision.json'))['adopt_distractor_data']))")
  echo "[$(date +%T)] distractor data adopted=$DIS" >> $L
  if [ "$DIS" = 1 ]; then P=10 bash pipe_gen_d1.sh dis; echo "[$(date +%T)] gen dis rc=$?" >> $L; fi
  [ -f logs/shares_made_final.txt ] || python make_shares_d1.py --dis $DIS > logs/shares_made_final.txt 2>&1
  echo "[$(date +%T)] CPU GEN DONE" >> $L ) &
G=$!
for d in logs/lock_*; do [ -d "$d" ] || continue; n=${d#logs/lock_}; [ -f data/eval_s/${n}.json ] || rmdir "$d"; done
# ---- GPU training queue (one at a time)
train() {   # arm seed pred_w
  local arm=$1 SD=$2 PW=$3 n=d1_$1_s$2; local R=logs/run_$n.txt
  if [ -f $R ] && grep -q "DONE $n" $R; then return 0; fi
  [ -f logs/tables_$arm.json ] || { $PY train_d1_gpu.py --manifest logs/manifest_$arm.json --shares logs/shares_$arm.json --out logs/tables_$arm.json --seed $SD --steps 32000 --pred_w $PW --tables_only 1 > logs/tables_$arm.txt 2>&1 || fail "tables $arm"; }
  python status.py C_train "학습 $n (32,000 스텝, GPU 하나씩)" ""
  echo "[$(date +%T)] START $n steps 32000 $( [ -f data/$n.pt.ckpt ] && echo resume )" >> $R
  $PY train_d1_gpu.py --manifest logs/manifest_$arm.json --shares logs/shares_$arm.json --out data/$n.pt --seed $SD --steps 32000 --pred_w $PW --resume 1 --val_every 2000 --ckpt_every 500 --snap_every 0 --sleep_ms 9 >> logs/${n}_train.txt 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || ! grep -q "DONE TRAIN data/$n.pt" logs/${n}_train.txt; then echo "[$(date +%T)] FAILED $n rc=$rc" >> $R; fail "train $n rc=$rc"; fi
  echo "[$(date +%T)] DONE $n" >> $R; sleep 20
}
waitfile() { while [ ! -f "$1" ]; do kill -0 $G 2>/dev/null || { [ -f "$1" ] || fail "missing $1 (gen ended)"; }; sleep 60; done; }
EVAL_PROCS=6 nohup python evalq_d1.py 1 > logs/evalq_w1_out.txt 2>&1 & A=$!
( while kill -0 $G 2>/dev/null; do sleep 60; done; EVAL_PROCS=6 python evalq_d1.py 2 > logs/evalq_w2_out.txt 2>&1 ) & B=$!
for SD in 10 11 12; do train base $SD 0; done
for SD in 13 14 15; do train p $SD 0.05; done
waitfile data/d1_mine.npz; waitfile data/d1_cf.npz
for SD in 16 17 18; do train mc $SD 0; done
waitfile logs/shares_made_final.txt; grep -q "CPU GEN DONE" $L || wait $G
DIS=$(python -c "import json;print(int(json.load(open('data/dis/decision.json'))['adopt_distractor_data']))")
waitfile data/d1_pers_e.npz; waitfile data/d1_pers_d.npz; [ "$DIS" = 1 ] && { waitfile data/d1_dis_e.npz; waitfile data/d1_dis_d.npz; }
for SD in 19 20 21; do train all $SD 0.05; done
wait $G
python status.py C_eval "평가 기다리는 중 (EVAL-R2 + EVAL-NPC)" ""
wait $A; wait $B
ls logs/evalfail_* 2>/dev/null && fail "some evals failed"
python status.py C_report "표·판정" ""
python table_d1.py > logs/table_d1_out.txt 2>&1 || fail "table_d1"
echo "[$(date +%T)] PIPE DONE" >> $L
python status.py post "파이프 끝: 독립 검사·RESULT.md 작성 중" ""
