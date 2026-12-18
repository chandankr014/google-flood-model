# OpenHydroNet on pyhydro basins (Krishna)

Runs Google's FloodHub model code ([google-research/flood-forecasting](https://github.com/google-research/flood-forecasting))
on basin data made by pyhydro. This repository holds only the glue: a data converter, configs, a runner
and a scoring script. The model code is installed from Google's repository and is not changed.

```
convert_pyhydro.py        pyhydro CSVs -> NetCDF the model reads (statics, streamflow, forcings)
configs/krishna_lumped.yml   experiment 1: watershed-average forcing
configs/krishna_zoned.yml    experiment 2: forcing split into 4 flow-distance bands (semi-distributed)
run_experiments.py        train + predict for each config and seed
compare.py                per-gauge, per-lead NSE/KGE, seed ensembles, pyhydro baselines
requirements.txt          Python packages (install PyTorch first)
data/   (not in git)      converted data, ~150 MB
runs/   (not in git)      trained models and predictions
```

## Set up a machine (Linux GPU server)

```bash
git clone https://github.com/google-research/flood-forecasting.git
git -C flood-forecasting checkout 5994051          # the version this was tested with
git clone <this repository> openhydronet_krishna
cd openhydronet_krishna

python3.12 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the CUDA build for the machine
pip install -r requirements.txt
pip install --no-deps -e ../flood-forecasting
python -c "import torch; print(torch.cuda.is_available())"             # must print True
```

## Get the data onto the machine (it is not in git)

Use either option:

- **Copy the converted data:** zip `data/04_krishna` (~150 MB), copy it over and unzip it into `data/`.
- **Convert on the server:** copy pyhydro's `outputs/04_krishna` (~750 MB, it needs `gauges/`, `forcings/`, `attributes/`), then run:
  ```bash
  python convert_pyhydro.py /path/to/outputs/04_krishna data/04_krishna             # pyhydro's 30 gauges
  python convert_pyhydro.py /path/to/outputs/04_krishna data/04_krishna --gauges all  # all 67 gauges, writes basins_67.txt
  ```
  With `--gauges all`, change the three `*_basin_file` lines in the configs to `basins_67.txt`.

## Run (from the repository root; all paths in the configs are relative)

```bash
python run_experiments.py configs/krishna_lumped.yml configs/krishna_zoned.yml --seeds 1 2 3 4 5
python compare.py runs/krishna_* --pyhydro /path/to/pyhydro-main/outputs/04_krishna/models
```

- `--gpu 1` picks another GPU. `--cpu` switches to CPU settings (hidden 128, no torch.compile; ~2.5 h per run).
- A quick check that everything works: `--epochs 1 --max-updates 5`.
- To run in the background on a server: `nohup python run_experiments.py ... > log.txt 2>&1 &`

## How the setup works

- One regional model for all gauges, with static attributes (area, climate, soil, dams...).
  The gauges and years match the pyhydro runs: train 1985-06 to 1995-05, test 1995-06 to 2005-05.
- Streamflow is converted to mm/day (Q * 86.4 / area). The loss is NSE, so every gauge counts equally.
- The model is a forecast model: one LSTM reads the past 365 days, a second one predicts the next 7 days.
  There are no archived IMD weather forecasts, so observed IMD forcing of the next 7 days stands in
  ("perfect forecast"). Lead day 1 is then a plain simulation. Lead 7 is an upper bound on real-forecast skill.
- Zoned: each gauge's upstream mini-catchments are sorted by flow distance to the gauge and split into
  4 equal-area bands (near to far). Rain, PET and temperature are given per band.
- `run evaluate` writes `test_metrics.csv`, but only for lead day 7. `compare.py` scores every lead day.

## Variables and their sources

| Config name | pyhydro file | Original source |
|---|---|---|
| `streamflow` (target, mm/day) | `gauges/streamflow.csv` | CWC discharge |
| `fc_imd_prcp/tmax/tmin/pet` | `gauges/forcings/<gauge>.csv` | IMD rain 0.25°, temperature 1°, Hargreaves PET |
| `fc_zone_prcp/pet/tavg_1..4` | `forcings/<mini_id>.csv` + `gauges.csv` + `attributes/topo.csv` | same, per distance band |
| topographic attributes | `gauges/attributes/topo.csv` | SRTM 30 m |
| climate attributes | `gauges/attributes/clim.csv` | IMD 1967-2025 |
| land cover attributes | `gauges/attributes/land.csv` | ESA WorldCover 2021 |
| soil attributes | `gauges/attributes/soil.csv` | HWSD v2.0 |
| geology attributes | `gauges/attributes/geol.csv` | GLHYMPS 2.0 |
| dam attributes | `gauges/attributes/anth.csv` | GRanD v1.1 |

`gauges/attributes/hydro.csv` is not used: it is computed from the observed streamflow.
