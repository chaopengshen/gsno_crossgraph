#!/usr/bin/env python3
"""Plot measured epoch time and allocated GPU memory from the timing runner JSON."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.paths import RESULTS_ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--output',type=Path,default=RESULTS_ROOT/'figures/training_timing.png')
    a=p.parse_args(); data=json.loads(a.input.read_text()); rows=data['results']
    names=[r['model'].replace('_','\n') for r in rows]
    # Prefer the actual epoch metric, never the full process time including setup/evaluation.
    times=[r['epoch_train_seconds_from_log'] for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,values,label in zip(axes,[times,[r['peak_cuda_allocated_gb'] for r in rows]],['Training seconds / epoch','Peak allocated GPU memory (GB)']):
        ax.bar(names,values);ax.set_ylabel(label);ax.tick_params(axis='x',labelsize=8)
    fig.suptitle(rows[0]['cuda_device_name']);fig.tight_layout()
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=250);plt.close(fig)
    print(a.output)

if __name__=='__main__': main()
