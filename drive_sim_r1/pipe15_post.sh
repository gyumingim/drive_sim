#!/bin/bash
# cyc15 post chain: after both eval workers finish -> gate decision (if not yet) -> final/gen tables -> viewer export -> logs/EVAL_DONE
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
until grep -q "WORKER DONE" logs/evalq15_w1.txt 2>/dev/null && grep -q "WORKER DONE" logs/evalq15_w2.txt 2>/dev/null; do sleep 30; done
echo "[$(date +%T)] workers done"
[ -f data/eval_s/gate15.json ] || python gate15.py > logs/gate15_out.txt 2>&1
python final_table15.py > logs/final_table15_out.txt 2>&1; echo "[$(date +%T)] final table exit $?"
python gen_table15.py > logs/gen_table15_out.txt 2>&1; echo "[$(date +%T)] gen table exit $?"
AD=$(python -c "import json;print(json.load(open('data/eval_s/gate15.json',encoding='utf-8'))['adopt'] or '')")
if [ -n "$AD" ] && [ -f data/eval_s/${AD}_final.json ]; then DRV="s12=$AD,s11=s11,s10=s10"; else DRV="s11=s11,H0=c15h_s0,s10=s10"; [ -f data/eval_s/c15h_s0_final.json ] || DRV="s11=s11,s10=s10"; fi
[ -f data/eval_s/s10_final.json ] || DRV=$(echo $DRV | sed 's/,s10=s10//')
echo "[$(date +%T)] export drivers $DRV"
python export_cyc15.py --drivers "$DRV" --n 8 --procs 14 > logs/export_cyc15.txt 2>&1; echo "[$(date +%T)] export exit $?"
date > logs/EVAL_DONE; echo "[$(date +%T)] POST DONE"
