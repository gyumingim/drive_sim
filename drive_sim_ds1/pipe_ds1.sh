#!/bin/bash
# ds1 pipeline (decisions.md). RESUMABLE: cd /c/Users/a3162/drive_sim_project/drive_sim_ds1 && nohup bash pipe_ds1.sh > logs/pipe_nohup.txt 2>&1 &
# finished evals (json exists) are skipped. CPU only. Never runs FINAL-LOCK.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 STUCK_CUT=200; set -a; . ../drive_sim_s1/e1flags.env; set +a
L=logs/pipe_ds1.txt; P=${P:-10}
S1=../drive_sim_s1/data; R2=../drive_sim_r2/data; OLD1=../drive_sim_s1/data/eval_s; OLDD=../drive_sim_d1/data/eval_s
st() { python status.py "$1" "$2" "$3" "${4:-$L}" >/dev/null 2>&1; }
log() { echo "[$(date '+%F %T')] $*" >> $L; }
fail() { st FAILED "실패: $1" ""; log "FAILED $1"; exit 1; }
ev() {   # name driver cond sub phase eta
  local f=data/eval/$1_$3_$4.json; [ -f $f ] && return 0
  log "EVAL $1 $3 $4"; st "$5" "평가 $1 / $3 / $4" "$6" logs/eval_$1_$3_$4.txt
  python ds_eval.py --name $1 --driver "$2" --cond $3 --sub $4 --procs $P > logs/eval_$1_$3_$4.txt 2>&1 || fail "eval $1 $3 $4"
  [ -f $f ] || fail "missing $f"; log "DONE $1 $3 $4 $(tail -1 logs/eval_$1_$3_$4.txt | cut -c1-200)"
}
log "=== pipe_ds1 start (P=$P)"
# 0. clean reproduction on 1/9 (600 runs)
ev expert "" clean ninth REPRO "~5 분"
ev s1_s33 $S1/s1_s33.pt clean ninth REPRO "~8 분"
ev r2_s3 $R2/r2_s3.pt clean ninth REPRO "~8 분"
if [ ! -f logs/repro_ok ]; then
  rm -f logs/repro.json
  python repro.py data/eval/expert_clean_ninth.json $OLDD/expert_evalr2.json >> $L 2>&1 && \
  python repro.py data/eval/s1_s33_clean_ninth.json $OLD1/s1_s33_evalr2.json >> $L 2>&1 && \
  python repro.py data/eval/r2_s3_clean_ninth.json $OLDD/r2_s3_evalr2.json >> $L 2>&1 || fail "clean rerun differs from old json (logs/repro.json) -> rerun clean in full"
  touch logs/repro_ok; log "repro OK"
fi
# 1. expert validity
ev expert "" D-all all VALID "~25 분"
for C in D-car D-ped D-park D-obj; do ev expert "" $C third VALID "~8 분"; done
python validity.py > logs/validity_out.txt 2>&1 || fail "validity (logs/validity.md)"
log "validity PASS"
# 2. students: s1 D-all full, then single types on 1/3
for SD in 31 32 33; do ev s1_s$SD $S1/s1_s$SD.pt D-all all S1_DALL "한 판 묶음 ~30 분"; done
for C in D-car D-ped D-park D-obj; do for SD in 31 32 33; do ev s1_s$SD $S1/s1_s$SD.pt $C third S1_TYPES "~12 분"; done; done
python analyze.py > logs/analyze_out.txt 2>&1 || log "analyze failed (s1)"
# 3. r2 comparison (D-all full)
for SD in 3 4 5; do ev r2_s$SD $R2/r2_s$SD.pt D-all all R2_DALL "~30 분"; done
python analyze.py > logs/analyze_out.txt 2>&1 || fail "analyze"
st DONE "모든 평가 끝. 분석 표 logs/table_ds1.md (RESULT.md 작성 중)" ""
log "PIPE DS1 DONE"
