"""Summarize diagnostic tensors without treating intentional early stops as episodes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def compare_traces(a, b):
    rows = []
    for p in sorted(a.glob('*.pt')):
        if not (b / p.name).exists() or p.name == 'cem_result.pt':
            continue
        x = torch.load(p, map_location='cpu', weights_only=False)
        y = torch.load(b / p.name, map_location='cpu', weights_only=False)
        for key in x:
            delta = (x[key].double() - y[key].double()).abs()
            rows.append({'file': p.name, 'field': key, 'identical': torch.equal(x[key], y[key]),
                         'different_elements': int(torch.count_nonzero(delta)),
                         'max_abs_difference': float(delta.max()), 'mean_abs_difference': float(delta.mean())})
    actions = []
    for directory in [a, b]:
        p = directory / 'cem_result.pt'
        if p.exists():
            result = torch.load(p, map_location='cpu', weights_only=False)
            actions.append(result[1][-1][0].tolist())
    return {'comparisons': rows, 'first_actions': actions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    pairs = [('original_msaa', 'sage_repeat_a', 'sage_repeat_b'),
             ('zero_msaa', 'msaa0_repeat_a', 'msaa0_repeat_b_full')]
    traces = {}
    for label, first, second in pairs:
        p, q = [a.input / name / 'trial_00013/repro' for name in [first, second]]
        if p.exists() and q.exists():
            traces[label] = compare_traces(p, q)
    variants = []
    for p in sorted((a.input / 'render_variants').glob('*/renderer/render_*.npz')):
        with np.load(p) as data:
            names = sorted({key.rsplit('_', 1)[0] for key in data.files if key.startswith('variant_')})
            for name in names:
                variants.append({'source': str(p), 'variant': name,
                                 'changed_channel_values_vs_first': [int(np.count_nonzero(data[name+'_0'] != data[f'{name}_{i}'])) for i in range(1, 10)]})
    (a.output / 'trace_comparisons.json').write_text(json.dumps(traces, indent=2) + '\n')
    (a.output / 'render_variants.json').write_text(json.dumps(variants, indent=2) + '\n')
    full = []
    for p in sorted(a.input.glob('*/trial_*/metrics.json')):
        m = json.loads(p.read_text())
        full.append({'source': str(p), 'seed': m['seed'], 'success': m['success'],
                     'final_cm': m['final_distance_m']*100, 'wall_s': m['trial_wall_s']})
    (a.output / 'completed_episodes.json').write_text(json.dumps(full, indent=2) + '\n')


if __name__ == '__main__':
    main()
