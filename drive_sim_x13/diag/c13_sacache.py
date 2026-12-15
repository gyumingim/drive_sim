"""precompute the offline stopage cache for every training file (same code path as train_s.load with SA=True). python diag/c13_sacache.py FILES(comma)"""
import sys, os, time
sys.path.insert(0, os.getcwd())
import train_s
train_s.SA = True
for f in sys.argv[1].split(','):
    t = time.time(); d = train_s.load(f); print('cache', f, int((d['sa_car'] > 0).sum()), int((d['sa_ego'] > 0).sum()), f'{time.time() - t:.0f}s', flush=True); del d
