#!/bin/bash
# r2 RESUMABLE pipeline: data (skip existing) -> share/loss tables -> eval queue (2 CPU workers, background) + GPU training seeds 3,4,5 ONE AT A TIME
# (finished seeds skipped, partial seeds resume from data/r2_sK.pt.ckpt) -> wait evals -> table + decision -> viewer export -> ALL_DONE.
# Re-run after a crash/reboot:  cd <S>/drive_sim_r2 && bash pipe_r2.sh
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
PY=/c/Users/a3162/AppData/Local/Programs/Python/Python312/python.exe   # CUDA torch (cu128)
L=logs/pipe_r2.txt; ph() { echo "$1|$2|$3" > logs/phase.txt; echo "[$(date +%T)] $1: $3" >> $L; }
fail() { ph failed "" "$1"; echo "[$(date +%T)] FAILED $1" >> $L; exit 1; }
pgrep -f status_loop_r2.sh > /dev/null || (nohup bash status_loop_r2.sh > /dev/null 2>&1 &)
ph data "~17:00" "장애물 DAgger 자료 (없으면 만듦)"
bash pipe_gen_r2.sh || fail "data generation"
for k in 0 1 2; do [ -f data/r2o_d$k.npz ] || fail "missing data/r2o_d$k.npz"; done
if [ ! -f logs/tables_r2.json ]; then
  ph tables "~17:00" "몫·손실 몫 표 (자료 읽어서 계산)"
  $PY train_r1_gpu.py --shares logs/shares_r2.json --out logs/tables_r2.json --seed 3 --steps 32000 --tables_only 1 > logs/tables_r2.txt 2>&1 || fail "tables (abort rule?)"
fi
grep -q "TABLES ONLY" logs/tables_r2.txt || fail "tables"
# stale eval locks from a crash (no json) -> remove
for d in logs/lock_*; do [ -d "$d" ] || continue; n=${d#logs/lock_}; [ -f data/eval_s/${n}_evalr1.json ] || rmdir "$d"; done
EVAL_PROCS=5 nohup python evalq_r2.py 1 > logs/evalq_r2_w1_out.txt 2>&1 & A=$!
sleep 5
EVAL_PROCS=5 nohup python evalq_r2.py 2 > logs/evalq_r2_w2_out.txt 2>&1 & B=$!
for SD in 3 4 5; do
  R=logs/run_r2_s$SD.txt
  if [ -f $R ] && grep -q "DONE r2_s$SD" $R; then echo "[$(date +%T)] skip r2_s$SD (done)" >> $L; continue; fi
  ph train "~17:00" "학습 r2_s$SD (32,000 스텝, GPU 하나씩)"
  echo "[$(date +%T)] START r2_s$SD steps 32000 gpu $( [ -f data/r2_s$SD.pt.ckpt ] && echo resume )" >> $R
  $PY train_r1_gpu.py --shares logs/shares_r2.json --out data/r2_s$SD.pt --seed $SD --steps 32000 --resume 1 --val_every 2000 --ckpt_every 500 --snap_every 0 --sleep_ms 9 >> logs/r2_s${SD}_train.txt 2>&1
  rc=$?
  if [ $rc -ne 0 ] || ! grep -q "DONE TRAIN data/r2_s$SD.pt" logs/r2_s${SD}_train.txt; then echo "[$(date +%T)] FAILED r2_s$SD rc=$rc" >> $R; fail "train r2_s$SD rc=$rc"; fi
  echo "[$(date +%T)] DONE r2_s$SD" >> $R
  sleep 20   # GPU cool-down
done
ph eval "~17:00" "EVAL-R1 평가 기다리는 중"
wait $A; wait $B
for n in r2_s3 r2_s4 r2_s5; do [ -f data/eval_s/${n}_evalr1.json ] || fail "missing eval $n"; done
ph report "~17:00" "표·판정"
python table_r2.py > logs/table_r2_out.txt 2>&1 || fail "table_r2"
if [ -f export_r2.py ]; then python export_r2.py > logs/export_r2.txt 2>&1 || fail "export_r2"; fi
echo "[$(date +%T)] PIPE DONE" >> $L
ph post "~17:00" "파이프 끝: 독립 검사·RESULT.md 작성 중"
