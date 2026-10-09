#!/usr/bin/env python3
"""Compare river models on the intersection of active reach IDs; no inference."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.common.paths import ARTIFACT_ROOT, RESULTS_ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=ARTIFACT_ROOT/'river/reported')
    p.add_argument('--output',type=Path,default=RESULTS_ROOT/'tables/river_common_reaches.csv')
    p.add_argument('--min-cv',type=float,default=0.05)
    a=p.parse_args()
    files={
        'SepGFNO':a.input_dir/'scgsno_mississippi_d50_trained_supp_metrics.csv',
        'Anchor-only':a.input_dir/'scgsno_mississippi_d50_random_anchor-only_supp_metrics.csv',
        'GraphSAGE+GRU':a.input_dir/'graphsage_gru/graphsage_gru_batched_yangtze_d50_ep150_mississippi_d50_trained_supp_metrics.csv',
    }
    tables={}
    for model,path in files.items():
        df=pd.read_csv(path).set_index('node_idx',verify_integrity=True)
        tables[model]=df[(df.cv>=a.min_cv)&np.isfinite(df.nse)]
    common=set.intersection(*(set(df.index) for df in tables.values()))
    if not common: raise ValueError('No common active reaches')
    metrics=['nse','kge','l2_error','high_flow_top2pct_l2_error','annual_max_peak_abs_pct_error','annual_max_peak_timing_error_h']
    rows=[]
    for model,df in tables.items():
        for metric in metrics:
            values=df.loc[sorted(common),metric].to_numpy()
            values=values[np.isfinite(values)]
            rows.append(dict(model=model,metric=metric,n_common=len(common),n_finite=len(values),
                             p10=np.percentile(values,10),median=np.median(values),p90=np.percentile(values,90)))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(a.output,index=False)
    print(f'{len(common)} common active reaches; {a.output}')

if __name__=='__main__': main()
