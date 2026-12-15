cd /tmp/claude/b2ff6dea35ed22b8/b0a73375-a577-4a98-9610-8572114f0310/scratchpad/drive_sim_x9
until grep -q DIAG2_DONE logs/diag2.txt; do sleep 5; done
run() { echo "[$(date +%T)] CTRL_FIX9=$1 ${@:2}"; CTRL_FIX9=$1 python diag/c9_diag.py "${@:2}" > logs/diag3_$(echo "${@:2}" | tr ' =/' '___' | cut -c1-60).txt 2>&1; echo "exit $?"; }
run 1 cl s7s1i2fix=../drive_sim_x8/data/s7s1_iter2.pt 0 70000000 340 0
run 1 cl s7s0i2fix=../drive_sim_x8/data/s7s0_iter2.pt 0 70000000 340 0
echo DIAG3_DONE
