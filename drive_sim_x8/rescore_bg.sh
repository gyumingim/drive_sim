#!/bin/bash
# cyc8 obj-fault fix (2026-12-10): gate evals for the never-gated iter0 checkpoints + a determinism check of s7s1_iter1 dev scen, all with fixed scen.py
cd "$(dirname "$0")"
echo "[$(date +%T)] start"
bash gate_eval8.sh s7s0_iter0_fix data/s7s0_iter0.pt 7 logs > logs/fix_s7s0_iter0.txt 2>&1 &
bash gate_eval8.sh s7s1_iter0_fix data/s7s1_iter0.pt 7 logs > logs/fix_s7s1_iter0.txt 2>&1 &
wait
echo "[$(date +%T)] iter0 gates done"
python scen_eval.py --student data/s7s1_iter1.pt --name s7s1_iter1_fixchk --suite scen --scen_seed0 900050 --procs 14 > logs/fix_chk_a.txt 2>&1
python scen_eval.py --student data/s7s1_iter1.pt --name s7s1_iter1_fixchk --suite scen --scen_seed0 900000 --fams uns --procs 14 > logs/fix_chk_b.txt 2>&1
echo "[$(date +%T)] ALL DONE"
