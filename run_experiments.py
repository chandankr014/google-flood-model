"""Train and predict one or more configs over several seeds.

Run from the repository root:

    python run_experiments.py configs/krishna_lumped.yml configs/krishna_zoned.yml --seeds 1 2 3 4 5
    python run_experiments.py configs/krishna_lumped.yml --cpu --epochs 2     # quick check, no GPU
    python run_experiments.py configs/krishna_lumped.yml --gpu 1             # use the second GPU

For every config and seed this writes runs/_configs/<name>_seed<k>.yml, runs `train`, then `infer`
on the test period. Afterwards: python compare.py runs/krishna_*
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

CPU_OVERRIDES = {
    'device': 'cpu',
    'compile': False,
    'hidden_size': 128,
    'max_updates_per_epoch': 200,
    'validate_every': 10,
    'save_weights_every': 10,
}


def run(*args: str) -> None:
    cmd = [sys.executable, '-m', 'googlehydrology.run', *args]
    print('>>', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('configs', nargs='+', type=Path)
    p.add_argument('--seeds', nargs='+', type=int, default=[1])
    p.add_argument('--cpu', action='store_true', help='CPU settings (see CPU_OVERRIDES)')
    p.add_argument('--gpu', type=int, default=None, help='GPU index, e.g. 0 or 1')
    p.add_argument('--epochs', type=int, default=None, help='override epochs (e.g. 2 for a quick test)')
    p.add_argument('--max-updates', type=int, default=None, help='override max_updates_per_epoch')
    p.add_argument('--skip-infer', action='store_true')
    a = p.parse_args()

    out_dir = Path('runs/_configs')
    out_dir.mkdir(parents=True, exist_ok=True)

    for cfg_path in a.configs:
        base = yaml.safe_load(cfg_path.read_text())
        for seed in a.seeds:
            cfg = dict(base)
            cfg['seed'] = seed
            cfg['experiment_name'] = f"{base['experiment_name']}_seed{seed}"
            if a.cpu:
                cfg.update(CPU_OVERRIDES)
            elif a.gpu is not None:
                cfg['device'] = f'cuda:{a.gpu}'
            if a.epochs:
                cfg['epochs'] = a.epochs
                cfg['save_weights_every'] = min(cfg.get('save_weights_every', 1), a.epochs)
                cfg['validate_every'] = min(cfg.get('validate_every', 1), a.epochs)
            if a.max_updates:
                cfg['max_updates_per_epoch'] = a.max_updates
            seed_cfg = out_dir / f"{cfg['experiment_name']}.yml"
            seed_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))

            before = set(Path(cfg['run_dir']).glob(f"{cfg['experiment_name']}_*"))
            run('train', '--config-file', str(seed_cfg))
            new = sorted(set(Path(cfg['run_dir']).glob(f"{cfg['experiment_name']}_*")) - before)
            if not new:
                raise RuntimeError(f"no run folder for {cfg['experiment_name']} in {cfg['run_dir']}")
            run_dir = new[-1]
            print(f'trained: {run_dir}', flush=True)
            if not a.skip_infer:
                run('infer', '--run-dir', str(run_dir))


if __name__ == '__main__':
    main()
