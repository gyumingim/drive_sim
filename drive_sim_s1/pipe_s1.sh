#!/bin/bash
# s1 pipeline (decisions.md). RESUMABLE: cd /c/Users/a3162/drive_sim_project/drive_sim_s1 && nohup bash pipe_s1.sh &
# finished steps are skipped; training resumes from data/s1_sNN.pt.ckpt. Never runs FINAL-LOCK.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 STUCK_CUT=200; set -a; . ./e1flags.env; set +a
PY=/c/Users/a3162/AppData/Local/Programs/Python/Python312/python.exe   # CUDA torch (same as BASE2)
L=logs/pipe_s1.txt; D1=../drive_sim_d1/data
st() { python status.py "$1" "$2" "$3" "${4:-$L}" >/dev/null 2>&1; }
log() { echo "[$(date '+%F %T')] $*" >> $L; }
fail() { st FAILED "S1 실패: $1" "" ; log "FAILED $1"; exit 1; }
gen() {   # name, args...
  local n=$1; shift; local f=data/$n.npz
  [ -f $f ] && { log "skip $f"; return 0; }
  log "gen $f $*"; st S1_gen "새 모양 자료 생성 $n" "$GEN_ETA" logs/gen_$n.txt
  python d1gen.py "$@" --mapgen s1 --procs ${P:-12} --out $f > logs/gen_$n.txt 2>&1; local rc=$?
  { [ $rc -eq 0 ] && [ -f $f ]; } || fail "gen $n rc=$rc"; log "done $f"
}
train() {   # seed
  local SD=$1 n=s1_s$1; local R=logs/run_$n.txt
  if [ -f $R ] && grep -q "DONE $n" $R; then return 0; fi
  st S1_train "학습 $n (32,000 스텝, r2/BASE2 조리법, GPU 하나씩)" "한 시드 ~20 분" logs/${n}_train.txt
  log "START $n"; echo "[$(date +%T)] START $n" >> $R
  $PY train_d1_gpu.py --manifest logs/manifest_s1.json --shares logs/shares_s1.json --out data/$n.pt --seed $SD --steps 32000 --pred_w 0 --resume 1 --val_every 2000 --ckpt_every 500 --snap_every 0 --sleep_ms 9 >> logs/${n}_train.txt 2>&1
  local rc=$?
  { [ $rc -eq 0 ] && grep -q "DONE TRAIN data/$n.pt" logs/${n}_train.txt; } || { echo "[$(date +%T)] FAILED $n rc=$rc" >> $R; fail "train $n rc=$rc"; }
  echo "[$(date +%T)] DONE $n" >> $R; log "DONE $n"; sleep 10
}
evalr2() {   # name (background, like BASE2)
  local n=$1; [ -f data/eval_s/${n}_evalr2.json ] && return 0
  local pf=logs/progress_${n}_evalr2.txt   # resume guard: an eval of the same model still running (progress written every 250 runs)
  if [ -f $pf ] && [ $(( $(date +%s) - $(stat -c %Y $pf) )) -lt 900 ]; then log "EVAL $n already running (progress $(cat $pf)) - not restarted"; WAITPF="$WAITPF $n"; return 0; fi
  rm -f logs/evalfail_$n
  ( python evalset.py --suite evalr2 --student data/$n.pt --name $n --procs ${EP:-6} > logs/eval_${n}_evalr2.txt 2>&1; rc=$?
    [ $rc -eq 0 ] && [ -f data/eval_s/${n}_evalr2.json ] && log "EVAL DONE $n" || { log "EVAL FAILED $n rc=$rc"; touch logs/evalfail_$n; } ) &
  log "EVAL START $n (bg)"
}

log "=== pipe_s1 start"
mkdir -p data/eval_s
# 1. new-kind map data = half the episodes of each BASE2 map file, same drivers / options (decisions.md 4)
GEN_ETA="자료 4 파일 ~25 분"
gen s1_map_e --mode std --episodes 1500 --seed0 8000000000 --fams uns --map_frac 1.0 --levels 0,0.5,1.0
gen s1_map_d --mode std --episodes 750  --seed0 8010000000 --fams uns --map_frac 1.0 --policy ../drive_sim_r2/data/r2_s3.pt,../drive_sim_r2/data/r2_s4.pt,../drive_sim_r2/data/r2_s5.pt
gen s1_map_a --mode std --episodes 500  --seed0 8020000000 --fams uns --map_frac 1.0 --policy $D1/d1_base_s10.pt,$D1/d1_base_s11.pt,$D1/d1_base_s12.pt --dpert 1
gen s1_map_b --mode std --episodes 400  --seed0 8030000000 --fams uns --map_frac 1.0 --policy $D1/d1_b2a_s30.pt,$D1/d1_b2a_s30.pt,$D1/d1_base_s10.pt --dpert 1

# 2. manifest + shares (BASE2's exactly + 4 new files)
if [ ! -f logs/manifest_s1.json ]; then
python - <<'EOF' || fail manifest
import json, time
m = json.load(open('../drive_sim_d1/logs/manifest_b2.json', encoding='utf-8'))
base = [dict(f) for f in m['files']]
new = [dict(file='drive_sim_s1/data/s1_map_e.npz', tag=''), dict(file='drive_sim_s1/data/s1_map_d.npz', tag='dag'),
       dict(file='drive_sim_s1/data/s1_map_a.npz', tag='dag'), dict(file='drive_sim_s1/data/s1_map_b.npz', tag='dag')]
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), arm='s1', files=base + new, inputs=['../drive_sim_d1/logs/manifest_b2.json (created %s)' % m['created']],
           note='S1: BASE2 files unchanged + signalised Y / 5-way procedural map episodes (bucket map/other)')
json.dump(out, open('logs/manifest_s1.json', 'w', encoding='utf-8'), indent=1)
s = json.load(open('../drive_sim_d1/logs/shares_base.json', encoding='utf-8'))
s.update(arm='s1', copied=time.strftime('%Y-%m-%d %H:%M:%S'), copied_from='../drive_sim_d1/logs/shares_base.json (created %s; used by BASE2)' % s['created'])
json.dump(s, open('logs/shares_s1.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
EOF
log "manifest/shares written"
fi
# 3. share table + bucket table check BEFORE training
st S1_share "몫 표 만들기 (학습 전 확인)" "~3 분" logs/share_table.txt
[ -f logs/share_table.md ] || python diag/share_table.py logs/manifest_s1.json logs/shares_s1.json > logs/share_table.txt 2>&1 || fail "share table out of range (logs/share_table.md)"
if [ ! -f logs/tables_s1.json ]; then
  $PY train_d1_gpu.py --manifest logs/manifest_s1.json --shares logs/shares_s1.json --out logs/tables_s1.json --seed 31 --steps 32000 --pred_w 0 --tables_only 1 > logs/tables_s1.txt 2>&1 || fail "tables s1"
fi
grep -q '버킷 표 확인' logs/share_table.md || python - <<'EOF' >> logs/share_table.txt 2>&1 || fail "bucket table differs from BASE2 outside map/other"
import json
a = {r['bucket']: r for r in json.load(open('logs/tables_s1.json'))['bucket_table']}
b = {r['bucket']: r for r in json.load(open('../drive_sim_d1/logs/tables_b2.json'))['bucket_table']}
bad = [k for k in a if k != 'map/other' and (a[k]['n_train'], a[k]['draw']) != (b[k]['n_train'], b[k]['draw'])]
print('bucket check: map/other n_train BASE2', b['map/other']['n_train'], '-> S1', a['map/other']['n_train'], '; other buckets identical:', not bad, bad)
lines = ['', '## 버킷 표 확인 (train_d1_gpu --tables_only)', '', '| 버킷 | BASE2 학습 표본 | S1 학습 표본 | 뽑기 % (둘 다) | 손실 몫 % BASE2 → S1 | 평균 무게 BASE2 → S1 |', '|---|---|---|---|---|---|']
for k in a:
    if a[k]['n_train'] or b[k]['n_train']:
        lines.append(f"| {k} | {b[k]['n_train']:,} | {a[k]['n_train']:,} | {a[k]['draw']} | {b[k]['loss']} → {a[k]['loss']} | {b[k]['mean_w']} → {a[k]['mean_w']} |")
lines.append(f"\n다른 버킷 동일: {'예' if not bad else '아니오 ' + str(bad)}")
open('logs/share_table.md', 'a', encoding='utf-8').write('\n'.join(lines) + '\n')
assert not bad
EOF
log "share table OK"
# 4. train 31/32/33 (one at a time), each evaluated in the background while the next trains (as BASE2)
for SD in 31 32 33; do train $SD; evalr2 s1_s$SD; done
st S1_eval "EVAL-R2 평가 기다리는 중 (3 모델, 각 5,400 판)" "~30–45 분"
wait
for n in $WAITPF; do until [ -f data/eval_s/${n}_evalr2.json ] || [ -f logs/evalfail_$n ]; do sleep 30; done; done   # evals started by an earlier run
ls logs/evalfail_s1_* 2>/dev/null && fail "S1 eval failed"
for SD in 31 32 33; do [ -f data/eval_s/s1_s${SD}_evalr2.json ] || fail "missing eval s1_s$SD"; done
python s1_judge.py > logs/s1_judge_out.txt 2>&1 || fail "s1_judge"
ADOPT=$(python -c "import json;print(json.load(open('data/eval_s/decision_s1.json'))['adopted'])")
EFF=$(python -c "import json;print(json.load(open('data/eval_s/decision_s1.json'))['effect'])")
log "S1 judged effect=$EFF adopted=$ADOPT"
st S1_judged "판정 끝: 효과=$EFF 채택=$ADOPT (logs/table_s1.md). RESULT.md 작성 중" ""
log "PIPE S1 DONE"
