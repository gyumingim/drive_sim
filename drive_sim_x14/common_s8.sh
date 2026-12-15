# shared settings for s7 (sourced)
R4D=../drive_sim/data; XD=../drive_sim_x/data; X5=../drive_sim_x5/data; X6=../drive_sim_x6/data; X7=../drive_sim_x7/data; X8=../drive_sim_x8/data
OLD="$R4D/r4_d0.npz,$R4D/r4_d1.npz,$R4D/r4_d2.npz,$XD/s1_d0.npz,$XD/s1_d1.npz,$XD/s1_d2.npz,$XD/s2_d0.npz,$XD/s2_d1.npz,$XD/s2_d2.npz,$XD/s3_d0.npz,$XD/s3_d1.npz,$XD/s3_d2.npz"
POST="$X5/s4_d0.npz,$X5/s4_d1.npz,$X5/s4_d2.npz,$X6/s5_d1.npz,$X7/s6_d0.npz,$X7/s6_d1.npz,$X7/s6_d2.npz"
MANW=${MANW:-6}
W="--borrow_weight 6 --man_weight $MANW --recent_frac 0.5 --drop_old_src obs --old_files 9 --drop_old_man 12 --w_cap 8 --w_total_cap 6 --man_cap 150 --stop_weight 1 --drop_ambig 1 --aux_weight 0.2 --max_share 35"
FAMS=uns,uns,rot,obs,obs,clo,clo,clo,aly,sch
