#!/bin/bash
# BASE2 pipeline (decisions.md M6). RESUMABLE: cd <S>/drive_sim_d1 && bash pipe_b2.sh   (finished steps skipped; training resumes from .ckpt)
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 STUCK_CUT=200; set -a; . ./e1flags.env; set +a
PY=/c/Users/a3162/AppData/Local/Programs/Python/Python312/python.exe   # CUDA torch
L=logs/pipe_b2.txt; RES="cd S/drive_sim_d1 && bash pipe_b2.sh"
st() { python status.py "$1" "$2" "" >/dev/null 2>&1; python -c "
import json;s=json.load(open('status.json',encoding='utf-8'));s['resume']='$RES   (S = scratchpad; done steps are skipped)';s['latest_log']='$L'
json.dump(s,open('status.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)"; }
fail() { st failed "BASE2: $1"; echo "[$(date +%T)] FAILED $1" >> $L; exit 1; }
log() { echo "[$(date +%T)] $*" >> $L; }
gen() {   # name, args...
  local n=$1; shift; local f=data/$n.npz
  [ -f $f ] && { log "skip $f"; return 0; }
  log "gen $f $*"; st B2_gen "BASE2 데이터 생성 $n"
  python d1gen.py "$@" --procs ${P:-12} --out $f > logs/gen_$n.txt 2>&1; local rc=$?
  { [ $rc -eq 0 ] && [ -f $f ]; } || fail "gen $n rc=$rc"; log "done $f"
}
manifest() {   # name files...
  local n=$1; shift; [ -f logs/manifest_$n.json ] && return 0
  python - "$n" "$@" <<'EOF' || fail "manifest"
import json, sys, time
n, extra = sys.argv[1], sys.argv[2:]
m = json.load(open('logs/manifest_base.json', encoding='utf-8'))
m['files'] += [dict(file=f'drive_sim_d1/data/{f}.npz', tag='dag') for f in extra]
m.update(arm=n, created=time.strftime('%Y-%m-%d %H:%M:%S'), note='BASE2 (M6): core + DAgger rounds with DPert, fixed-expert labels')
json.dump(m, open(f'logs/manifest_{n}.json', 'w', encoding='utf-8'), indent=1)
EOF
  cp logs/shares_base.json logs/shares_$n.json
}
train() {   # arm seed
  local arm=$1 SD=$2 n=d1_$1_s$2; local R=logs/run_$n.txt
  if [ -f $R ] && grep -q "DONE $n" $R; then return 0; fi
  [ -f logs/tables_$arm.json ] || { $PY train_d1_gpu.py --manifest logs/manifest_$arm.json --shares logs/shares_$arm.json --out logs/tables_$arm.json --seed $SD --steps 32000 --pred_w 0 --tables_only 1 > logs/tables_$arm.txt 2>&1 || fail "tables $arm"; }
  st B2_train "BASE2 학습 $n (32,000 스텝, r2 레시피, GPU 하나씩)"
  log "START $n"; echo "[$(date +%T)] START $n" >> $R
  $PY train_d1_gpu.py --manifest logs/manifest_$arm.json --shares logs/shares_$arm.json --out data/$n.pt --seed $SD --steps 32000 --pred_w 0 --resume 1 --val_every 2000 --ckpt_every 500 --snap_every 0 --sleep_ms 9 >> logs/${n}_train.txt 2>&1
  local rc=$?
  { [ $rc -eq 0 ] && grep -q "DONE TRAIN data/$n.pt" logs/${n}_train.txt; } || { echo "[$(date +%T)] FAILED $n rc=$rc" >> $R; fail "train $n rc=$rc"; }
  echo "[$(date +%T)] DONE $n" >> $R; log "DONE $n"; sleep 10
}
evalr2() {   # name (background)
  local n=$1; [ -f data/eval_s/${n}_evalr2.json ] && return 0
  ( python evalset.py --suite evalr2 --student data/$n.pt --name $n --procs ${EP:-6} > logs/eval_${n}_evalr2.txt 2>&1; rc=$?
    [ $rc -eq 0 ] && [ -f data/eval_s/${n}_evalr2.json ] && log "EVAL DONE $n" || { log "EVAL FAILED $n rc=$rc"; touch logs/evalfail_$n; } ) &
}
log "=== pipe_b2 start"
[ -f logs/stopgo_r2.json ] || { python diag/stopgo.py logs/stopgo_r2.json $(cat logs/r2_files.txt) > logs/stopgo_r2.txt 2>&1 & }
DR=data/d1_base_s10.pt,data/d1_base_s11.pt,data/d1_base_s12.pt
FAMS2=rot,rot,rot,uns,uns,uny,uny,obs,clo,sch,aly
gen d1b2_A_scen --mode std --episodes 5000 --seed0 7000000000 --fams $FAMS2 --map_frac 0 --policy $DR --dpert 1
gen d1b2_A_map  --mode std --episodes 1000 --seed0 7010000000 --fams uns --map_frac 1.0 --policy $DR --dpert 1
manifest b2a d1b2_A_scen d1b2_A_map
train b2a 30
DR2=data/d1_b2a_s30.pt,data/d1_b2a_s30.pt,data/d1_base_s10.pt
gen d1b2_B_scen --mode std --episodes 4000 --seed0 7100000000 --fams $FAMS2 --map_frac 0 --policy $DR2 --dpert 1
gen d1b2_B_map  --mode std --episodes 800 --seed0 7110000000 --fams uns --map_frac 1.0 --policy $DR2 --dpert 1
# stop & go table (before BASE2 training)
wait
[ -f logs/stopgo_d1b2.json ] || python diag/stopgo.py logs/stopgo_d1b2.json $(python -c "import json;print(' '.join(f['file'] for f in json.load(open('logs/manifest_base.json'))['files']))") drive_sim_d1/data/d1b2_A_scen.npz drive_sim_d1/data/d1b2_A_map.npz drive_sim_d1/data/d1b2_B_scen.npz drive_sim_d1/data/d1b2_B_map.npz > logs/stopgo_d1b2.txt 2>&1 || fail stopgo
[ -f logs/stopgo_d1.json ] || python diag/stopgo.py logs/stopgo_d1.json $(python -c "import json;print(' '.join(f['file'] for f in json.load(open('logs/manifest_base.json'))['files']))") > logs/stopgo_d1.txt 2>&1 || fail stopgo
python - <<'EOF' || fail "stopgo table"
import json
R = {k: json.load(open(f'logs/stopgo_{k}.json'))['counts'] for k in ('r2', 'd1', 'd1b2')}
fams = [f for f in ('rot', 'uns', 'obs', 'clo', 'aly', 'sch', 'map') if any(f in R[k] for k in R)]
L = ['# 정지 & 선생님 출발 표본 수 (|v|<0.3, 라벨 마지막 점 > 5 m) — BASE2 학습 전', '', '| 가족 | r2 데이터 (옛 라벨) | d1 BASE 데이터 | d1 BASE2 데이터 |', '|---|---|---|---|']
for f in fams:
    L.append(f'| {f} | ' + ' | '.join(f"{R[k].get(f, {}).get('stop_go', 0):,} / {R[k].get(f, {}).get('n', 0):,}" for k in ('r2', 'd1', 'd1b2')) + ' |')
L.append(f"| 합 | " + ' | '.join(f"{sum(v['stop_go'] for kk, v in R[k].items() if not kk.startswith('_')):,} / {sum(v['n'] for kk, v in R[k].items() if not kk.startswith('_')):,}" for k in ('r2', 'd1', 'd1b2')) + ' |')
L += ['', '칸 = 정지&출발 수 / 전체 표본 수. uny 는 uns 에 포함. r2 는 옛 선생님 라벨이라 "출발" 판정이 다를 수 있음 (가정).']
open('logs/stopgo_table.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))
EOF
log "stopgo table written"
manifest b2 d1b2_A_scen d1b2_A_map d1b2_B_scen d1b2_B_map
for SD in 31 32 33; do train b2 $SD; evalr2 d1_b2_s$SD; done
st B2_eval "BASE2 EVAL-R2 평가 기다리는 중 (3 모델)"
wait
ls logs/evalfail_d1_b2_* 2>/dev/null && fail "BASE2 eval failed"
python b2_judge.py > logs/b2_judge_out.txt 2>&1 || fail "b2_judge"
PASS=$(python -c "import json;print(json.load(open('data/eval_s/decision_b2.json'))['passed'])")
log "BASE2 passed=$PASS"
st B2_done "BASE2 판정 passed=$PASS (logs/table_b2.md)"
log "PIPE B2 DONE"
