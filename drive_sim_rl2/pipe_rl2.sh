#!/bin/bash
# rl2 RESUMABLE pipeline. Re-run after a crash/reboot:  cd <S>/drive_sim_rl2 && bash pipe_rl2.sh
# sanity -> RL seeds 0,1,2 (CPU rollouts + CPU PPO; per-iteration checkpoints; seed-0 collapse check) -> shared control data ctl_d0
# (r2 drives, expert labels) -> control fine-tunes ctl_s0..2 (GPU, one at a time, 500-step checkpoints) -> eval queue (INT-2 + EVAL-R1;
# skip existing jsons) -> table + decision.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 RL_DEV=cpu
PY=/c/Users/a3162/AppData/Local/Programs/Python/Python312/python.exe   # CUDA torch (cu128)
L=logs/pipe_rl2.txt; ph() { echo "$1|$2|$3" > logs/phase.txt; echo "[$(date +%T)] $1: $3" >> $L; }
fail() { ph failed "" "$1"; echo "[$(date +%T)] FAILED $1" >> $L; exit 1; }
if ! { [ -f logs/status_loop.pid ] && kill -0 $(cat logs/status_loop.pid) 2>/dev/null; }; then nohup bash status_loop_rl2.sh > /dev/null 2>&1 & echo $! > logs/status_loop.pid; fi
for d in logs/lock_*; do [ -d "$d" ] || continue; t=${d#logs/lock_}; [ -f data/eval_s/${t}.json ] || rmdir "$d"; done   # stale eval locks
[ -f logs/eval_procs_w1 ] || echo 3 > logs/eval_procs_w1
nohup python evalq_rl2.py 1 > logs/evalq_rl2_w1_out.txt 2>&1 & A=$!
if [ ! -f logs/sanity_rl2.json ]; then
  ph sanity "+15m" "점검: 짧은 시작 유효성 + 보상 순서"
  python sanity_rl2.py --n 150 --nb 240 --procs 11 > logs/sanity_rl2.txt 2>&1 || fail "sanity"
fi
python -c "import json,sys; c=json.load(open('logs/sanity_rl2.json'))['checks']; bad=[f for f in c['fails'] if ' r2 short success' not in f]; sys.exit(0 if c['order_ok'] and not bad else 1)" || fail "sanity checks did not pass (gate: decisions.md Amendment B)"
for K in 0 1 2; do
  if [ -f logs/done_rl_s$K ]; then echo "[$(date +%T)] skip rl_s$K (done)" >> $L; continue; fi
  ph rl "~$((60*(3-K)))m left for RL" "RL 학습 rl_s$K (200 반복 x 96 판)"
  python train_rl.py --seed $K --iters 200 --eps 96 --procs 11 >> logs/rl_s${K}_train.txt 2>&1
  rc=$?
  if [ $rc -ne 0 ] || ! grep -q "DONE RL rl_s$K" logs/rl_s${K}_train.txt; then touch logs/trainfail_rl_s$K; fail "rl_s$K rc=$rc"; fi
  if [ $K -eq 0 ]; then python check_short.py 0 > logs/short_check_out.txt 2>&1 || fail "short-run collapse check (seed 0)"; fi
  touch logs/done_rl_s$K
done
if [ ! -f data/ctl_d0.npz ]; then
  ph ctlgen "+60m" "대조군 자료 ctl_d0 (r2 운전, 선생님 라벨, 19200 판, 세 대조군이 같이 씀)"
  DUAL11=1 STUCK_CUT=100 python gen_ctl.py --episodes 19200 --seed0 230000000 --policy data/student_r2.pt --out data/ctl_d0.npz --procs 11 > logs/gen_ctl_d0.txt 2>&1 || fail "gen ctl_d0"
fi
[ -f logs/shares_ctl0.json ] || python make_shares_ctl.py 0 > logs/shares_ctl0.txt 2>&1 || fail "shares ctl0"
echo 7 > logs/eval_procs_w1; echo 7 > logs/eval_procs_w2
nohup python evalq_rl2.py 2 > logs/evalq_rl2_w2_out.txt 2>&1 & B=$!
for K in 0 1 2; do
  [ -f logs/done_ctl_s$K ] && continue
  ph ctltrain "+30m" "대조군 미세조정 ctl_s$K (GPU) + 평가"
  $PY train_r1_gpu.py --shares logs/shares_ctl0.json --out data/ctl_s$K.pt --seed $((20 + K)) --steps 4000 --lr 1.5e-4 --init data/student_r2.pt --ctl 0 \
      --max_share 40 --ref data/student_r2.pt --resume 1 --val_every 1000 --ckpt_every 500 --snap_every 0 --sleep_ms 9 >> logs/ctl_s${K}_train.txt 2>&1
  if grep -q "DONE TRAIN data/ctl_s$K.pt" logs/ctl_s${K}_train.txt; then touch logs/done_ctl_s$K; else touch logs/trainfail_ctl_s$K; fail "ctl_s$K train"; fi
done
ph eval "+2h" "INT-2 · EVAL-R1 평가 기다리는 중"
wait $A; wait $B
for t in r2_s4_int2 r2_s3_int2 r2_s5_int2 expert_int2 rl_s0_int2 rl_s1_int2 rl_s2_int2 ctl_s0_int2 ctl_s1_int2 ctl_s2_int2 rl_s0_evalr1 rl_s1_evalr1 rl_s2_evalr1 ctl_s0_evalr1 ctl_s1_evalr1 ctl_s2_evalr1; do
  [ -f data/eval_s/$t.json ] || fail "missing eval $t"
done
ph report "+5m" "표·판정"
python table_rl2.py > logs/table_rl2_out.txt 2>&1 || fail "table_rl2"
echo "[$(date +%T)] PIPE DONE" >> $L
ph post "+40m" "파이프 끝: 장면 보기·독립 검사·RESULT.md"
