#!/usr/bin/env python3
"""Pivot the held-out PDE evaluator CSV and append equal-geometry means."""
import argparse
from pathlib import Path
import pandas as pd
from scripts.common.paths import RESULTS_ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--output',type=Path,default=RESULTS_ROOT/'tables/pde_heldout.csv')
    a=p.parse_args(); df=pd.read_csv(a.input)
    if df.empty: raise ValueError('Input has no evaluated geometries')
    table=df.pivot(index='geometry',columns='model',values=['vorticity_l2','velocity_l2'])
    table.loc['Mean']=table.mean()
    a.output.parent.mkdir(parents=True,exist_ok=True);table.to_csv(a.output)
    print(a.output)

if __name__=='__main__': main()
