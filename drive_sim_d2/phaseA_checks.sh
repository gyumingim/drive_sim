#!/bin/bash
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
python tests/test_d2.py > logs/tests_phaseA.txt 2>&1; echo "tests rc=$?" > logs/phaseA_checks.txt
bash tests/smoke_train.sh; echo "smoke rc=$?" >> logs/phaseA_checks.txt
rm -f logs/m2stats/sanity_*
for m in probe m2; do python d2_m2sanity.py $m ../drive_sim_r2/data/student_r2.pt r2 60 > logs/m2sanity_r2_$m.txt 2>&1; echo "sanity $m rc=$?" >> logs/phaseA_checks.txt; done
echo CHECKS_DONE >> logs/phaseA_checks.txt
