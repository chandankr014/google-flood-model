"""Score OpenHydroNet runs per gauge and per lead day, next to the pyhydro baselines.

Needs `run infer --run-dir <run>` first (it writes test/model_epochXXX/test_results.zarr).

    python compare.py runs/krishna_*
    python compare.py runs/krishna_* --pyhydro ../pyhydro-main/outputs/04_krishna/models

Runs named <experiment>_seed<k>_* are also averaged into one ensemble per experiment.

Writes comparison_per_gauge.csv and prints median NSE / KGE over gauges.
time_step 1 = same-day flow (a simulation, comparable to pyhydro), 7 = seven days ahead.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    m = ~np.isnan(obs) & ~np.isnan(sim)
    if m.sum() < 30:
        return np.nan
    o, s = obs[m], sim[m]
    return 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)


def kge(obs: np.ndarray, sim: np.ndarray) -> float:
    m = ~np.isnan(obs) & ~np.isnan(sim)
    if m.sum() < 30:
        return np.nan
    o, s = obs[m], sim[m]
    r = np.corrcoef(o, s)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def load_results(run: Path) -> tuple[xr.Dataset, str]:
    files = sorted(run.glob('test/model_epoch*/test_results.zarr'))
    if not files:
        raise FileNotFoundError(f'{run}: no test_results.zarr; run `run infer --run-dir {run}` first')
    return xr.open_zarr(files[-1]).sel(freq='1D').load(), files[-1].parent.name


def score(ds: xr.Dataset, label: str) -> pd.DataFrame:
    rows = []
    for basin in ds.basin.values:
        for ts in ds.time_step.values:
            o = ds.streamflow_obs.sel(basin=basin, time_step=ts).values
            s = np.clip(ds.streamflow_sim.sel(basin=basin, time_step=ts).values, 0, None)  # as clip_targets_to_zero
            rows.append({'gauge': str(basin), 'lead_day': int(ts), 'NSE': nse(o, s), 'KGE': kge(o, s)})
    df = pd.DataFrame(rows)
    df['model'] = label
    return df


def score_runs(runs: list[Path]) -> pd.DataFrame:
    frames, groups = [], {}
    for run in runs:
        ds, epoch = load_results(run)
        frames.append(score(ds, f'{run.name} ({epoch})'))
        if '_seed' in run.name:
            groups.setdefault(run.name.split('_seed')[0], []).append(ds)
    for name, dss in groups.items():
        if len(dss) > 1:
            ens = dss[0].copy()
            sims = [np.clip(d.streamflow_sim.values, 0, None) for d in dss]
            ens['streamflow_sim'] = (dss[0].streamflow_sim.dims, np.mean(sims, axis=0))
            frames.append(score(ens, f'{name} ENSEMBLE of {len(dss)} seeds'))
    return pd.concat(frames)


def pyhydro_baselines(models_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(models_dir.glob('*/*_metrics_ens.xlsx')):
        d = pd.read_excel(f)
        rows.append(pd.DataFrame({
            'gauge': d['Gauge_ID'], 'lead_day': 0, 'NSE': d['test_nse_ens'], 'KGE': np.nan,
            'model': f'pyhydro {f.parent.name}',
        }))
    return pd.concat(rows) if rows else pd.DataFrame()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--pyhydro', type=Path, default=Path('../pyhydro-main/outputs/04_krishna/models'),
                   help='pyhydro models folder with *_metrics_ens.xlsx; skipped if missing')
    p.add_argument('--out', type=Path, default=Path('comparison_per_gauge.csv'))
    a = p.parse_args()

    runs = [r for r in a.runs if r.is_dir() and r.name != '_configs']
    df = score_runs(runs)
    if a.pyhydro.is_dir():
        base = pyhydro_baselines(a.pyhydro)
        df = pd.concat([df, base[base.gauge.isin(df.gauge.unique())]])
    df.to_csv(a.out, index=False)

    summary = df.groupby(['model', 'lead_day']).agg(
        gauges=('NSE', 'count'), NSE_median=('NSE', 'median'), KGE_median=('KGE', 'median'),
        NSE_above_0_7=('NSE', lambda x: int((x > 0.7).sum())),
    )
    pd.set_option('display.width', 160)
    print(summary.round(3).to_string())
    print('\nlead_day 0 = pyhydro (forcing up to the day before); 1 = same day; 7 = seven days ahead')
    print(f'per-gauge table: {a.out.resolve()}')


if __name__ == '__main__':
    main()
