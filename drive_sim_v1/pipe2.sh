#!/bin/bash
# PHASE 2 pipeline (resumable): wait for train data -> pack -> train LSS + IPM in parallel (CPU unless GPU free) -> eval -> web export
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
until grep -aq "^DONE train" logs/gen_train.log 2>/dev/null; do sleep 30; done
[ -f data/val_meta.json ] || python -W ignore pack.py val > logs/pack.log 2>&1
[ -f data/train_meta.json ] || python -W ignore pack.py train >> logs/pack.log 2>&1
python -W ignore train.py --lift lss --steps 4000 > logs/train_lss.out 2>&1 &
python -W ignore train.py --lift ipm --steps 4000 > logs/train_ipm.out 2>&1 &
wait
python -W ignore eval_bev.py > logs/eval.log 2>&1
python -W ignore web_export.py > logs/web_export.log 2>&1
echo PIPE2_DONE >> logs/pipe2.log
