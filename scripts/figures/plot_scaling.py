#!/usr/bin/env python3
"""Plot final reported scaling tables; this does not regenerate model evaluations."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from scripts.common.paths import ARTIFACT_ROOT, RESULTS_ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tables',type=Path,default=ARTIFACT_ROOT/'pde/scaling')
    p.add_argument('--output',type=Path,default=RESULTS_ROOT/'figures/reported_scaling.png')
    a=p.parse_args()
    f=pd.read_csv(a.tables/'sepfno_scaling_seeds.csv')
    t=pd.read_csv(a.tables/'septransolver_scaling.csv')
    seeds=f[['seed_101','seed_202','seed_303']]
    fig,ax=plt.subplots(figsize=(6,4))
    ax.errorbar(f.pool,seeds.mean(axis=1),yerr=seeds.std(axis=1,ddof=1),marker='o',capsize=4,label='SepFNO: 3 seeds, mean ± SD')
    ax.plot(t.pool,t['mean'],'s--',label='SepTransolver: single run')
    ax.set(xlabel='Training geometries',ylabel='Mean relative vorticity L2',title='Five unseen geometries (reported values)')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=250);plt.close(fig)
    print(a.output)

if __name__=='__main__': main()
