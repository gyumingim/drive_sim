#!/bin/bash
# r4: procedural maps + personalities + defensive expert; warm start from r3; DAgger x2. Training cap ~38 min.
set -e
echo "[$(date +%T)] D0 expert data (procedural)"; python gen_g.py --episodes 3000 --seed0 1000000 --out data/r4_d0.npz > data/r4_d0_log.txt 2>&1
echo "[$(date +%T)] iter0 train"; python train_g.py --data data/r4_d0.npz --out data/student_r4_iter0.pt --init data/student_r3.pt --lr 7e-4 --epochs 6 --minutes 14 > data/r4_iter0_train.txt 2>&1
python eval.py --ckpt data/student_r4_iter0.pt --tag r4_iter0 --export 0 2>&1 | grep EVAL
echo "[$(date +%T)] DAgger 1 rollouts"; python gen_g.py --episodes 1500 --seed0 2000000 --policy data/student_r4_iter0.pt --out data/r4_d1.npz > data/r4_d1_log.txt 2>&1
echo "[$(date +%T)] iter1 train"; python train_g.py --data data/r4_d0.npz,data/r4_d1.npz --out data/student_r4_iter1.pt --init data/student_r4_iter0.pt --lr 5e-4 --epochs 3 --minutes 12 > data/r4_iter1_train.txt 2>&1
python eval.py --ckpt data/student_r4_iter1.pt --tag r4_iter1 --export 0 2>&1 | grep EVAL
echo "[$(date +%T)] DAgger 2 rollouts"; python gen_g.py --episodes 1500 --seed0 3000000 --policy data/student_r4_iter1.pt --out data/r4_d2.npz > data/r4_d2_log.txt 2>&1
echo "[$(date +%T)] iter2 train"; python train_g.py --data data/r4_d0.npz,data/r4_d1.npz,data/r4_d2.npz --out data/student_r4_iter2.pt --init data/student_r4_iter1.pt --lr 5e-4 --epochs 3 --minutes 12 > data/r4_iter2_train.txt 2>&1
python eval.py --ckpt data/student_r4_iter2.pt --tag r4_iter2 --export 0 2>&1 | grep EVAL
cp data/student_r4_iter2.pt data/student_r4.pt
echo "[$(date +%T)] PIPELINE DONE"
