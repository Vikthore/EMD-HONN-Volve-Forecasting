import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from PyEMD import EMD
from ..utils.io import load_yaml, ensure_parent

def decompose(series, max_imf=8, max_siftings=10):
    x = np.asarray(series, dtype=float)
    emd = EMD()
    emd.MAX_IMF = int(max_imf)
    emd.MAX_ITERATION = int(max_siftings)
    imfs = emd.emd(x)
    if imfs.size == 0:
        residual = x.copy()
        return pd.DataFrame({'RESIDUAL': residual})
    residual = x - imfs.sum(axis=0)
    data = {f'IMF{i+1}': imfs[i] for i in range(imfs.shape[0])}
    data['RESIDUAL'] = residual
    return pd.DataFrame(data)

def select_top(df, keep_top=3):
    imf_cols = [c for c in df.columns if c.startswith('IMF')]
    if not imf_cols:
        return df[['RESIDUAL']]
    energies = {c: float((df[c]**2).sum()) for c in imf_cols}
    top = sorted(imf_cols, key=lambda c: energies[c], reverse=True)[:int(keep_top)]
    return df[top + ['RESIDUAL']]

def main(args):
    data_cfg = load_yaml(args.config)
    emd_cfg = load_yaml(args.emd)
    fpath = data_cfg['paths']['field_daily_csv']
    df = pd.read_csv(fpath, parse_dates=['date'])
    comp = decompose(df['oil_rate'], max_imf=emd_cfg['max_imf'], max_siftings=emd_cfg['max_siftings'])
    comp.index = df['date']
    # Save full decomposition
    out_all = data_cfg['paths']['emd_csv'].replace('.csv', '_full.csv')
    ensure_parent(out_all)
    comp.to_csv(out_all, index_label='date')
    # Save selected components
    keep_top = emd_cfg.get('keep_top_imfs', 3)
    sel = select_top(comp, keep_top=keep_top)
    sel.to_csv(data_cfg['paths']['emd_csv'], index_label='date')
    print(f"Saved EMD components to {data_cfg['paths']['emd_csv']} (top {keep_top} IMFs + residual).")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--emd', required=True)
    main(ap.parse_args())
