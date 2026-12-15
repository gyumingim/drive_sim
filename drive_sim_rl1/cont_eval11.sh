#!/bin/bash
# cyc11 continuity: 920000..199 clo only for the 6 checkpoints (after the seed-0 final queue)
cd "$(dirname "$0")"
until grep -q "FINAL EVAL DONE" logs/pipe_final_c.txt; do sleep 20; done
MODELS="c11c_s0=data/c11c_s0.pt c11f_s0=data/c11f_s0.pt c11s_s0=data/c11s_s0.pt c11c_s1=data/c11c_s1.pt c11f_s1=data/c11f_s1.pt c11s_s1=data/c11s_s1.pt" SEED0=920000 TAG=final10 FAMS=clo PROCS=${PROCS:-4} bash final_eval10.sh
