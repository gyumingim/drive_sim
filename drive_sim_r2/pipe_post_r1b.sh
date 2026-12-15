#!/bin/bash
# r1b: eval queue (2 workers, idempotent) -> table/decision -> viewer export (overwrites ../drive_sim_x/r1 with r1b vs s12 vs expert)
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
python evalq_r1b.py 1 > logs/evalqb_w1_out.txt 2>&1 & A=$!
sleep 20
python evalq_r1b.py 2 > logs/evalqb_w2_out.txt 2>&1 & B=$!
wait $A; wait $B
for n in r1b_s0 r1b_s1 r1b_s2; do [ -f data/eval_s/${n}_evalr1.json ] || { echo "[$(date +%T)] MISSING eval $n" >> logs/pipe_post_r1b.txt; exit 1; }; done
python table_r1b.py > logs/table_r1b_out.txt 2>&1 || { echo "[$(date +%T)] FAILED table_r1b" >> logs/pipe_post_r1b.txt; exit 1; }
echo "[$(date +%T)] table done" >> logs/pipe_post_r1b.txt
python export_r1b.py > logs/export_r1b.txt 2>&1 || { echo "[$(date +%T)] FAILED export_r1b" >> logs/pipe_post_r1b.txt; exit 1; }
echo "[$(date +%T)] POST DONE" >> logs/pipe_post_r1b.txt
