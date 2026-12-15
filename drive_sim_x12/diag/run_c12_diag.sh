#!/bin/bash
cd "$(dirname "$0")/.."
python diag/c12_diag.py uns s10 data/student_s10.pt 72000000 500 8 > logs/c12diag_uns_s10.txt 2>&1; echo "[$(date +%T)] uns s10 done"
python diag/c12_diag.py clo s10 data/student_s10.pt 72100000 300 8 > logs/c12diag_clo_s10.txt 2>&1; echo "[$(date +%T)] clo s10 done"
python diag/c12_diag.py uns s9 data/student_s9.pt 72000000 500 8 > logs/c12diag_uns_s9.txt 2>&1; echo "[$(date +%T)] uns s9 done"
python diag/c12_diag.py uns ex "" 72000000 500 8 > logs/c12diag_uns_ex.txt 2>&1; echo "[$(date +%T)] uns ex done"
echo "DIAG ALL DONE"
