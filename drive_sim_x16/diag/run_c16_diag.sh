#!/bin/bash
# cyc16 diagnosis runs (diag seeds only: 77,000,000- held uns, 77,100,000- all-way slice)
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8
HELD=1 python diag/c16_diag.py uns s12 data/student_s12.pt 77000000 500 7 > logs/c16diag_uns_s12.txt 2>&1; echo "uns s12 exit $?" &
HELD=0 CTRL16=allstop python diag/c16_diag.py uns aw_s12 data/student_s12.pt 77100000 300 7 > logs/c16diag_aw_s12.txt 2>&1; echo "aw s12 exit $?" 
wait
HELD=0 CTRL16=allstop python diag/c16_diag.py uns aw_ex "" 77100000 300 12 > logs/c16diag_aw_ex.txt 2>&1; echo "aw ex exit $?"
echo DIAG DONE
