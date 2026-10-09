"""Summarize canonical raw evaluations, keeping seed and target variation distinct."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scripts.common.paths import RESULTS_ROOT

TARGETS={'car_with_semicircular_wheel_arches','cup_shape','square_spiral_bar','stylized_pistol_geometry','toothed_saw'}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('input',type=Path); ap.add_argument('--output',type=Path,default=RESULTS_ROOT / 'pde/seeded_scaling_summary.csv'); args=ap.parse_args()
    groups=defaultdict(dict)
    for r in json.loads(args.input.read_text()):
        label=r['ckpt']; pool,seed=label.split('g_s'); key=(int(pool),int(seed))
        if r['geo'] in groups[key]:raise ValueError(f'Duplicate evaluation {label} {r["geo"]}')
        groups[key][r['geo']]=r['rel_l2']
    rows=[]
    for pool in [5,6,7,9,12]:
        means=[]
        for seed in [101,202,303]:
            g=groups[(pool,seed)]
            if set(g)!=TARGETS:raise ValueError(f'Incomplete targets for {pool}g_s{seed}: {set(g)}')
            means.append(float(np.mean(list(g.values()))))
        rows.append(dict(pool=pool,seed_101=means[0],seed_202=means[1],seed_303=means[2],mean=np.mean(means),seed_std=np.std(means, ddof=1),seed_std_population=np.std(means)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for row in rows:print(row)
if __name__=='__main__':main()
