#!/bin/bash
# rl1 RESUMABLE pipeline. Re-run after a crash/reboot:  cd <S>/drive_sim_rl1 && bash pipe_rl1.sh
# sanity -> RL seeds 0,1,2 (CPU rollouts + GPU PPO server; per-iteration checkpoints; seed 0 short-run collapse check) ->
# control data ctl_d0..2 (r2 drives, expert labels) -> control fine-tunes ctl_s0..2 (GPU, one at a time, 500-step checkpoints) ->
# EVAL-R1 queue (background workers; skip existing jsons) -> table + decision -> viewer export.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
PY=/c/Users/a3162/AppData/Local/Programs/Python/Python312/python.exe   # CUDA torch (cu128)
L=logs/pipe_rl1.txt; ph() { echo "$1|$2|$3" > logs/phase.txt; echo "[$(date +%T)] $1: $3" >> $L; }
fail() { ph failed "" "$1"; echo "[$(date +%T)] FAILED $1" >> $L; exit 1; }
pgrep -f status_loop_rl1.sh > /dev/null || (nohup bash status_loop_rl1.sh > /dev/null 2>&1 &)
for d in logs/lock_*; do [ -d "$d" ] || continue; n=${d#logs/lock_}; [ -f data/eval_s/${n}_evalr1.json ] || rmdir "$d"; done   # stale eval locks
EVAL_PROCS=5 nohup python evalq_rl1.py 1 > logs/evalq_rl1_w1_out.txt 2>&1 & A=$!
if [ ! -f logs/sanity_rl.json ]; then
  ph sanity "~16:15" "보상 점검 (선생님·r2·무작위·정지)"
  python sanity_rl.py --n 240 --procs 15 > logs/sanity_rl.txt 2>&1 || fail "sanity"
fi
for K in 0 1 2; do
  if [ -f logs/done_rl_s$K ]; then echo "[$(date +%T)] skip rl_s$K (done)" >> $L; continue; fi
  ph rl "~17:10" "RL 학습 rl_s$K (40 반복 x 48 판)"
  python train_rl.py --seed $K --iters 40 --eps 48 --procs 11 >> logs/rl_s${K}_train.txt 2>&1
  rc=$?
  if [ $rc -ne 0 ] || ! grep -q "DONE RL rl_s$K" logs/rl_s${K}_train.txt; then touch logs/trainfail_rl_s$K; fail "rl_s$K rc=$rc"; fi
  if [ $K -eq 0 ]; then python check_short.py 0 > logs/short_check_out.txt 2>&1 || fail "short-run collapse check (seed 0)"; fi
  touch logs/done_rl_s$K
done
for K in 0 1 2; do
  if [ ! -f data/ctl_d$K.npz ]; then
    ph ctlgen "~17:50" "대조군 자료 ctl_d$K (r2 운전, 선생님 라벨, 1920 판)"
    DUAL11=1 STUCK_CUT=100 python gen_ctl.py --episodes 1920 --seed0 $((94000000 + 1000000 * K)) --policy data/student_r2.pt --out data/ctl_d$K.npz --procs 11 > logs/gen_ctl_d$K.txt 2>&1 || fail "gen ctl_d$K"
  fi
  [ -f logs/shares_ctl$K.json ] || python make_shares_ctl.py $K > logs/shares_ctl$K.txt 2>&1 || fail "shares ctl$K"
  # GPU fine-tune in the background chain (one at a time): wait for the previous one
  if [ -n "$G" ]; then wait $G || fail "ctl train (previous)"; fi
  if [ ! -f logs/done_ctl_s$K ]; then
    ( $PY train_r1_gpu.py --shares logs/shares_ctl$K.json --out data/ctl_s$K.pt --seed $((10 + K)) --steps 3000 --lr 1.5e-4 --init data/student_r2.pt --ctl $K \
        --max_share 40 --ref data/student_r2.pt --resume 1 --val_every 1000 --ckpt_every 500 --snap_every 0 --sleep_ms 9 >> logs/ctl_s${K}_train.txt 2>&1 \
      && grep -q "DONE TRAIN data/ctl_s$K.pt" logs/ctl_s${K}_train.txt && touch logs/done_ctl_s$K ) || (touch logs/trainfail_ctl_s$K; exit 1) &
    G=$!
  fi
done
ph ctltrain "~18:10" "대조군 미세조정 마무리 + EVAL-R1"
EVAL_PROCS=9 nohup python evalq_rl1.py 2 > logs/evalq_rl1_w2_out.txt 2>&1 & B=$!
if [ -n "$G" ]; then wait $G || fail "ctl train"; fi
ph eval "~18:40" "EVAL-R1 평가 기다리는 중"
wait $A; wait $B
for n in rl_s0 rl_s1 rl_s2 ctl_s0 ctl_s1 ctl_s2; do [ -f data/eval_s/${n}_evalr1.json ] || fail "missing eval $n"; done
ph report "~18:50" "표·판정"
python table_rl1.py > logs/table_rl1_out.txt 2>&1 || fail "table_rl1"
echo "[$(date +%T)] PIPE DONE" >> $L
ph post "~19:20" "파이프 끝: 장면 보기·독립 검사·RESULT.md"
