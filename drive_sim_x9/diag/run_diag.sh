cd C:/Users/a3162/AppData/Local/Temp/claude/b2ff6dea35ed22b8/b0a73375-a577-4a98-9610-8572114f0310/scratchpad/drive_sim_x9
for spec in "s7=../drive_sim_x8/data/student_s7.pt 1 71000000 300" "s7=../drive_sim_x8/data/student_s7.pt 0 70000000 340" "s7s1i2=../drive_sim_x8/data/s7s1_iter2.pt 0 70000000 340" "s7s0i2=../drive_sim_x8/data/s7s0_iter2.pt 0 70000000 340" "s7s0i1=../drive_sim_x8/data/s7s0_iter1.pt 0 70000000 340" "s7s1i2=../drive_sim_x8/data/s7s1_iter2.pt 1 71000000 300"; do
  echo "[$(date +%T)] cl $spec"; python diag/c9_diag.py cl $spec > logs/diag_cl_$(echo $spec | cut -d= -f1)_$(echo $spec | cut -d' ' -f2).txt 2>&1; echo "exit $?"
done
echo DIAG_CL_DONE
