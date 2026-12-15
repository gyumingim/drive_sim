#!/bin/bash
# eval queue (2 workers) -> tables/decision -> viewer export. Exit codes checked.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
python evalq_r1.py 1 > logs/evalq_w1_out.txt 2>&1 & A=$!
sleep 20
python evalq_r1.py 2 > logs/evalq_w2_out.txt 2>&1 & B=$!
wait $A; ra=$?; wait $B; rb=$?
echo "[$(date +%T)] eval workers exit $ra $rb" >> logs/pipe_post.txt
for n in s12 expert r1_s0 r1_s1 r1_s2; do [ -f data/eval_s/${n}_evalr1.json ] || { echo "[$(date +%T)] MISSING eval $n" >> logs/pipe_post.txt; }; done
python table_r1.py > logs/table_r1_out.txt 2>&1 || { echo "[$(date +%T)] FAILED table_r1" >> logs/pipe_post.txt; exit 1; }
echo "[$(date +%T)] table done" >> logs/pipe_post.txt
python export_r1.py > logs/export_r1.txt 2>&1 || { echo "[$(date +%T)] FAILED export_r1" >> logs/pipe_post.txt; exit 1; }
echo "[$(date +%T)] POST DONE" >> logs/pipe_post.txt
