# -*- coding: UTF-8 -*-
"""
One-click reproduction of the XSimGCL assignment experiments.

Usage (from the ReChorus/src directory):
    python ../run_experiments.py --group main
    python ../run_experiments.py --group ablation
    python ../run_experiments.py --group all

Each configuration invokes ReChorus's main.py, stores the raw console log under
results/logs/, and appends the parsed test metrics to results/experiments.csv.
Re-running the script skips configurations that already have a recorded result,
so an interrupted experiment can simply be resumed.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'src')
RESULTS = os.path.join(HERE, 'results')
LOGS = os.path.join(RESULTS, 'logs')
CSV_PATH = os.environ.get('EXP_CSV', os.path.join(RESULTS, 'experiments.csv'))
FIELDS = ['group', 'name', 'dataset', 'model', 'seed', 'best_iter', 'time_s',
          'HR@5', 'NDCG@5', 'HR@10', 'NDCG@10', 'HR@20', 'NDCG@20', 'HR@50', 'NDCG@50', 'cmd']

COMMON = dict(
    path='../data/', emb_size=64, lr=1e-3, l2=1e-6,
    num_workers=0, gpu='0', epoch=100, early_stop=10, batch_size=2048,
)
ML_COMMON = dict(COMMON, epoch=60, batch_size=8192)


def build_cmd(model, dataset, seed=0, group='main', name=None, **kwargs):
    cfg = dict(ML_COMMON if dataset == 'ml-1m' else COMMON)
    cfg.update(kwargs)
    cfg.update(model_name=model, dataset=dataset, random_seed=seed)
    parts = [sys.executable, 'main.py']
    for k, v in cfg.items():
        parts += ['--' + k, str(v)]
    return ' '.join(parts), name or '{}_{}_s{}'.format(model, dataset, seed)


def experiments():
    exp = []
    # ---- main comparison: 3 same-category baselines + reproduced XSimGCL, 2 datasets ----
    # XSimGCL configuration selected on the Grocery dev set (see results/experiments.csv):
    # n_layers=3, layer_cl=1, cl_rate=0.02, eps=0.2, tau=0.15
    xs = dict(n_layers=3, layer_cl=1, cl_rate=0.02, eps=0.2, tau=0.15)
    for dataset in ['Grocery_and_Gourmet_Food', 'ml-1m']:
        exp.append(build_cmd('BPRMF', dataset))
        exp.append(build_cmd('LightGCN', dataset, n_layers=3))
        exp.append(build_cmd('BUIR', dataset))
        exp.append(build_cmd('XSimGCL', dataset, **xs))
        exp.append(build_cmd('XSimGCLPlus', dataset, deg_alpha=0.5, **xs))
    main = [(e[0], e[1], 'main') for e in exp]

    # ---- repeated runs with different random seeds (Grocery, key comparison) ----
    seeds = []
    for seed in [1, 2]:
        for model, kw in [('LightGCN', dict(n_layers=3)), ('XSimGCL', xs)]:
            cmd, name = build_cmd(model, 'Grocery_and_Gourmet_Food', seed=seed, **kw)
            seeds.append((cmd, name, 'seed'))

    # ---- ablation / hyper-parameter sensitivity (Grocery) ----
    abl = []
    abl_cases = [
        ('no_cl', 'XSimGCL', 'XSimGCL', dict(cl_rate=0.0)),           # = noisy LightGCN, no InfoNCE
        ('cl0.01', 'XSimGCL', 'XSimGCL', dict(cl_rate=0.01)),
        ('cl0.2', 'XSimGCL', 'XSimGCL', dict(cl_rate=0.2)),           # default value of the paper
        ('eps0.05', 'XSimGCL', 'XSimGCL', dict(eps=0.05)),
        ('eps0.5', 'XSimGCL', 'XSimGCL', dict(eps=0.5)),
        ('layer3', 'XSimGCL', 'XSimGCL', dict(layer_cl=3)),
        ('tau0.5', 'XSimGCL', 'XSimGCL', dict(tau=0.5)),
        ('deg0', 'XSimGCLPlus', 'XSimGCLPlus', dict(deg_alpha=0.0)),  # = original XSimGCL
        ('deg1.0', 'XSimGCLPlus', 'XSimGCLPlus', dict(deg_alpha=1.0)),
    ]
    for suffix, tag, model, override in abl_cases:
        kw = dict(xs)
        kw.update(override)
        cmd, _ = build_cmd(model, 'Grocery_and_Gourmet_Food', **kw)
        abl.append((cmd, tag + '_' + suffix, 'ablation'))

    return {'main': main, 'seed': seeds, 'ablation': abl,
            'all': main + seeds + abl}


def parse(log):
    metrics = {}
    m = re.search(r'Test After Training: \(([^)]*)\)', log)
    if m:
        for pair in m.group(1).split(','):
            k, v = pair.split(':')
            metrics[k.strip()] = float(v)
    m = re.search(r'Best Iter\(dev\)=\s*(\d+)', log)
    best = m.group(1) if m else ''
    m = re.search(r'Best Iter\(dev\)=.*?\[([\d.]+) s\]', log)
    t = m.group(1) if m else ''
    return best, t, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', default='all')
    args = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)

    done = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, encoding='utf-8') as f:
            for row in csv.DictReader(f):
                done.add(row['name'])

    for cmd, name, group in experiments()[args.group]:
        if name in done:
            print('[skip] ' + name, flush=True)
            continue
        print('[run ] {} :: {}'.format(name, cmd), flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, shell=True, cwd=SRC,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace')
        log = proc.stdout
        with open(os.path.join(LOGS, name + '.txt'), 'w', encoding='utf-8') as f:
            f.write(log)
        if proc.returncode != 0:
            print('[FAIL] {} (exit {}), see results/logs/{}.txt'.format(name, proc.returncode, name), flush=True)
            print(log[-2000:], flush=True)
            continue
        best, t, metrics = parse(log)
        row = dict(group=group, name=name, dataset=re.search(r'--dataset (\S+)', cmd).group(1),
                   model=re.search(r'--model_name (\S+)', cmd).group(1),
                   seed=re.search(r'--random_seed (\S+)', cmd).group(1),
                   best_iter=best, time_s=t, cmd=cmd)
        row.update(metrics)
        write_header = not os.path.exists(CSV_PATH)
        with open(CSV_PATH, 'a', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
            if write_header:
                w.writeheader()
            w.writerow(row)
        print('[done] {} HR@5={} NDCG@5={} best_iter={} wall={:.0f}s'.format(
            name, metrics.get('HR@5'), metrics.get('NDCG@5'), best, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
