"""Convert one pyhydro basin output (e.g. 04_krishna) into NetCDF files that
OpenHydroNet (google-flood-forecast) reads directly.

Output layout (point the config's *_data_dir keys at these folders):

    <out>/statics/attributes.nc     (basin)        gauge static attributes
    <out>/targets/streamflow.nc     (basin, date)  streamflow in mm/day
    <out>/dynamics/imd.nc           (basin, date)  forcings, two flavours:
        lumped : imd_prcp, imd_tmax, imd_tmin, imd_tavg, imd_pet
                 (watershed average, pyhydro gauges/forcings/<gauge>.csv)
        zoned  : zone_prcp_1..K, zone_pet_1..K, zone_tavg_1..K
                 (semi-distributed: the gauge's upstream mini-catchments are
                  split into K equal-area bands by flow distance to the gauge,
                  near -> far; each band gets its own area-weighted forcing)
        fc_<name>: every variable above again with a lead_time dimension
                 (1..lead-days), built from the observed forcing ("perfect forecast")
    <out>/basins_<n>.txt            gauge list for the config

Usage:
    python convert_pyhydro.py D:/IITD/pyhydro-main/outputs/04_krishna D:/IITD/openhydronet_krishna/data/04_krishna
    python convert_pyhydro.py <in> <out> --zones 4 --gauges all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

FORCING_COLUMNS = {
    'prcp(mm/day)': 'prcp',
    'tmax(C)': 'tmax',
    'tmin(C)': 'tmin',
    'tavg(C)': 'tavg',
    'pet(mm/day)': 'pet',
}
ZONE_VARIABLES = ('prcp', 'pet', 'tavg')
STATIC_GROUPS = ('topo', 'clim', 'land', 'soil', 'geol', 'anth')  # never 'hydro': it is computed from streamflow


def read_forcing(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df[['year', 'month', 'day']])
    df.index.name = 'date'
    return df[list(FORCING_COLUMNS)].rename(columns=FORCING_COLUMNS).astype('float32')


def pick_gauges(src: Path, which: str, gauges_csv: pd.DataFrame) -> list[str]:
    if which == 'all':
        return gauges_csv.loc[gauges_csv.status == 'ok', 'station_code'].tolist()
    if which == 'selected':
        # The 30 gauges used by the pyhydro LLSTM/DLSTM runs, so results compare 1:1.
        for cfg in sorted((src / 'models').glob('*/selection_config.json')):
            return json.loads(cfg.read_text())['selected']
        raise FileNotFoundError('No models/*/selection_config.json found; use --gauges all or a file')
    return [line.strip() for line in Path(which).read_text().splitlines() if line.strip()]


def build_statics(src: Path, gauges: list[str], extra: pd.DataFrame | None) -> xr.Dataset:
    frames = []
    for group in STATIC_GROUPS:
        df = pd.read_csv(src / 'gauges' / 'attributes' / f'{group}.csv', index_col='station_code')
        frames.append(df.select_dtypes(include=[np.number]))
    df = pd.concat(frames, axis=1)
    df = df.loc[:, ~df.columns.duplicated()]
    if extra is not None:
        df = df.join(extra)
    df = df.loc[gauges]
    df = df.loc[:, df.notna().all()]  # drop columns with gaps (e.g. first_dam_year)
    df.index = df.index.astype(str)
    df.index.name = 'basin'
    return xr.Dataset.from_dataframe(df.astype('float32'))


def build_targets(src: Path, gauges: list[str], area: pd.Series) -> xr.Dataset:
    q = pd.read_csv(src / 'gauges' / 'streamflow.csv')
    q.index = pd.to_datetime(q[['year', 'month', 'day']])
    q.index.name = 'date'
    q = q[gauges].astype('float64')
    q[q < 0] = np.nan
    mm_per_day = q * 86.4 / area.loc[gauges]  # m3/s -> mm/day over the watershed
    da = xr.DataArray(
        mm_per_day.T.values.astype('float32'),
        coords={'basin': np.array(gauges, dtype=str), 'date': mm_per_day.index.values},
        dims=('basin', 'date'),
        attrs={'units': 'mm/day', 'note': 'Q[m3/s] * 86.4 / area_km2'},
    )
    return xr.Dataset({'streamflow': da})


def build_dynamics(src: Path, gauges: list[str], gauges_csv: pd.DataFrame, zones: int):
    lumped = {g: read_forcing(src / 'gauges' / 'forcings' / f'{g}.csv') for g in gauges}
    dates = lumped[gauges[0]].index
    data = {}
    for var in FORCING_COLUMNS.values():
        arr = np.stack([lumped[g].reindex(dates)[var].values for g in gauges])
        data[f'imd_{var}'] = (('basin', 'date'), arr.astype('float32'))

    zone_area_frac = None
    if zones > 0:
        topo = pd.read_csv(src / 'attributes' / 'topo.csv', dtype={'mini_id': str}).set_index('mini_id')
        info = gauges_csv.set_index('station_code')
        cache: dict[str, pd.DataFrame] = {}

        def mini(mid: str) -> pd.DataFrame:
            if mid not in cache:
                cache[mid] = read_forcing(src / 'forcings' / f'{mid}.csv').reindex(dates)
            return cache[mid]

        zone_arrays = {f'zone_{v}_{k}': [] for v in ZONE_VARIABLES for k in range(1, zones + 1)}
        fracs = []
        for g in gauges:
            minis = [m.strip().zfill(7) for m in str(info.loc[g, 'upstream_mini_ids']).split(';')]
            outlet = str(info.loc[g, 'outlet_mini_id']).zfill(7)
            t = topo.loc[minis, ['area_km2', 'dist_to_outlet_km']].copy()
            # flow distance from each mini to this gauge (both lie on the same flow path to the sea)
            t['dist'] = (t['dist_to_outlet_km'] - topo.loc[outlet, 'dist_to_outlet_km']).clip(lower=0)
            t = t.sort_values('dist')
            cum = t['area_km2'].cumsum() / t['area_km2'].sum()
            # equal-area bands; a mini belongs to the band holding its area midpoint
            mid = cum - t['area_km2'] / t['area_km2'].sum() / 2
            t['zone'] = np.minimum((mid * zones).astype(int) + 1, zones)
            frac_row = []
            for k in range(1, zones + 1):
                members = t[t.zone == k]
                if members.empty:  # tiny watershed with fewer minis than zones: reuse the lumped forcing
                    for v in ZONE_VARIABLES:
                        zone_arrays[f'zone_{v}_{k}'].append(lumped[g].reindex(dates)[v].values)
                    frac_row.append(0.0)
                    continue
                w = members['area_km2'] / members['area_km2'].sum()
                for v in ZONE_VARIABLES:
                    zone_arrays[f'zone_{v}_{k}'].append(
                        sum(mini(m)[v].values * wi for m, wi in w.items())
                    )
                frac_row.append(float(members['area_km2'].sum() / t['area_km2'].sum()))
            fracs.append(frac_row)
            print(f'  zones {g}: {len(minis)} minis, area fractions {np.round(frac_row, 2).tolist()}')
        for name, rows in zone_arrays.items():
            data[name] = (('basin', 'date'), np.stack(rows).astype('float32'))
        zone_area_frac = pd.DataFrame(
            fracs, index=gauges, columns=[f'zone_area_frac_{k}' for k in range(1, zones + 1)]
        )

    ds = xr.Dataset(data, coords={'basin': np.array(gauges, dtype=str), 'date': dates.values})
    return ds, zone_area_frac


def add_perfect_forecasts(ds: xr.Dataset, lead_days: int) -> xr.Dataset:
    """Add fc_<var> with dims (basin, date, lead_time) from the observed forcing.

    Caravan-MultiMet convention: on issue date D, lead_time = k days is valid on D + k - 1,
    so lead 1 is day D itself. Observed values stand in for a weather forecast ("perfect
    forecast"): this measures the model, not the skill of a weather forecast.
    """
    leads = np.arange(1, lead_days + 1)
    out = {}
    for name, da in ds.data_vars.items():
        stacked = xr.concat([da.shift(date=-(k - 1)) for k in leads], dim='lead_time')
        out[f'fc_{name}'] = stacked.transpose('basin', 'date', 'lead_time').astype('float32')
    fc = xr.Dataset(out).assign_coords(lead_time=pd.to_timedelta(leads, unit='D'))
    fc['lead_time'].encoding['units'] = 'days'  # CF duration, decoded back to timedelta64
    return xr.merge([ds, fc])


def write(ds: xr.Dataset, path: Path) -> None:
    """NetCDF with zlib compression (forcing has many zero-rain days: much smaller files)."""
    enc = {v: {'zlib': True, 'complevel': 4} for v in ds.data_vars}
    ds.to_netcdf(path, encoding=enc)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('src', type=Path, help='pyhydro basin output, e.g. D:/IITD/pyhydro-main/outputs/04_krishna')
    p.add_argument('out', type=Path, help='destination folder')
    p.add_argument('--gauges', default='selected', help="'selected' (pyhydro's 30), 'all', or a text file of ids")
    p.add_argument('--zones', type=int, default=4, help='distance bands for the zoned inputs; 0 = lumped only')
    p.add_argument('--lead-days', type=int, default=7, help='perfect-forecast horizon in days (fc_* variables)')
    a = p.parse_args()

    gauges_csv = pd.read_csv(a.src / 'gauges' / 'gauges.csv', dtype={'outlet_mini_id': str})
    gauges = pick_gauges(a.src, a.gauges, gauges_csv)
    area = gauges_csv.set_index('station_code')['area_km2']
    print(f'{len(gauges)} gauges')

    for sub in ('statics', 'targets', 'dynamics'):
        (a.out / sub).mkdir(parents=True, exist_ok=True)

    dyn, zone_frac = build_dynamics(a.src, gauges, gauges_csv, a.zones)
    dyn = add_perfect_forecasts(dyn, a.lead_days)
    write(dyn, a.out / 'dynamics' / 'imd.nc')
    write(build_targets(a.src, gauges, area), a.out / 'targets' / 'streamflow.nc')
    statics = build_statics(a.src, gauges, zone_frac)
    write(statics, a.out / 'statics' / 'attributes.nc')
    (a.out / f'basins_{len(gauges)}.txt').write_text('\n'.join(gauges) + '\n')

    print('dynamics :', list(dyn.data_vars))
    print('statics  :', list(statics.data_vars))
    print(f'written to {a.out}')


if __name__ == '__main__':
    main()
