"""Merge per-task .npy files into train.npy + test.npy in the format MGN expects.

Usage: python merge_for_training.py <dataset_name> <out_data_dir> <n_train> <n_test>
"""
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import os, sys, glob
import numpy as np

dataset = sys.argv[1]              # e.g. standard_cylinder
out_dir = sys.argv[2]              # e.g. cylinder_flow_mgn/raw_dataset/cylinder_flow/standard_cylinder
n_train = int(sys.argv[3])         # e.g. 200
n_test = int(sys.argv[4])          # e.g. 40

per_task = f'{_DATA / "schmocker/native"}/{dataset}'
done = []
for d in sorted(os.listdir(per_task), key=lambda x: int(x.split('_')[1]) if x.startswith('task_') and x.split('_')[1].isdigit() else -1):
    if not d.startswith('task_'): continue
    npy = os.path.join(per_task, d, 'simdata_rest.npy')
    if os.path.isfile(npy):
        done.append(int(d.split('_')[1]))
done.sort()
print(f'available={len(done)} need={n_train+n_test}', flush=True)
if len(done) < n_train + n_test:
    print('NOT ENOUGH TASKS YET', flush=True); sys.exit(1)

train_idx = done[:n_train]
test_idx = done[n_train:n_train+n_test]
print(f'train tasks: {train_idx[:3]}..{train_idx[-3:]}', flush=True)
print(f'test  tasks: {test_idx[:3]}..{test_idx[-3:]}', flush=True)

def load(idxs):
    sims = []
    for i in idxs:
        npy = os.path.join(per_task, f'task_{i}', 'simdata_rest.npy')
        d = np.load(npy, allow_pickle=True)
        for s in d: sims.append(s)
    return np.array(sims, dtype=object)

os.makedirs(out_dir, exist_ok=True)
train = load(train_idx)
np.save(os.path.join(out_dir, 'train.npy'), train)
print(f'train.npy: {len(train)} sims, saved', flush=True)
test = load(test_idx)
np.save(os.path.join(out_dir, 'test.npy'), test)
print(f'test.npy: {len(test)} sims, saved', flush=True)
print('MERGE_OK')
