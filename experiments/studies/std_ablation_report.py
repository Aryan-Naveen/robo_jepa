"""Compare only matched seed/model episodes in the requested std ablation."""
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[2]


def main():
    runs={'.1':ROOT/'outputs/reach_9cm_comparison_20261201',
          '.07':ROOT/'outputs/reach_9cm_std007_20261201'}
    rows=[]
    for model in ['100m','1b']:
        for seed in [20,21]:
            dirs={std:root/f'below_09/{model}/seed_{seed:05d}' for std,root in runs.items()}
            trials={std:p/f'trial_{seed:05d}' for std,p in dirs.items()}
            if not all((p/'metrics.json').exists() for p in trials.values()):
                raise RuntimeError(f'Pair not finished: {model}, seed{seed}')
            configs={std:json.loads((p/'config.json').read_text()) for std,p in dirs.items()}
            excluded={'robot_init_std','output','port','master_port'}
            assert {k:v for k,v in configs['.1'].items() if k not in excluded} == {k:v for k,v in configs['.07'].items() if k not in excluded}
            for name in ['scene.json','goal_img_0.png','goal_img_1.png']:
                assert (trials['.1']/name).read_bytes()==(trials['.07']/name).read_bytes(),name
            for std,p in trials.items():
                m=json.loads((p/'metrics.json').read_text())
                rows.append({'model':model,'seed':seed,'std':float(std),'success':m['success'],
                             'goal_cm':100*m['final_distance_m'],'target_cm':100*m['final_distance_target_m'],
                             'wall_s':m['trial_wall_s'],'source':str(p/'metrics.json')})
    out=ROOT/'reports/reach_9cm_std_ablation_20261201';out.mkdir(exist_ok=True)
    (out/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    lines=['# Initial CEM std ablation:9cm ObstacleReach','',
           'Seeds20 and21, N256, MSAA0, eight actions, horizon2. Only initial std changes; std momentum remains0.3. '
           'Saved configs match apart from initial std and output/communication fields; scene metadata and both goal PNGs match exactly across settings.','',
           '| Model | Seed | Std0.1 goal error | Std0.07 goal error | Std0.1 →0.07 success |','|---|---:|---:|---:|---|']
    for model in ['100m','1b']:
        for seed in [20,21]:
            a,b=[next(r for r in rows if r['model']==model and r['seed']==seed and r['std']==std) for std in [.1,.07]]
            lines.append(f"| {model} | {seed} | {a['goal_cm']:.2f} cm | {b['goal_cm']:.2f} cm | {a['success']} → {b['success']} |")
    lines+=['','| Model | Initial std | Success | Mean goal error | Mean env-target error | Mean episode time |','|---|---:|---:|---:|---:|---:|']
    for model in ['100m','1b']:
        for std in [.1,.07]:
            rs=[r for r in rows if r['model']==model and r['std']==std]
            lines.append(f"| {model} | {std} | {sum(r['success'] for r in rs)}/2 | {statistics.mean(r['goal_cm'] for r in rs):.2f} cm | {statistics.mean(r['target_cm'] for r in rs):.2f} cm | {statistics.mean(r['wall_s'] for r in rs):.1f} s |")
    lines+=['','These two failure seeds test whether changing std explains their failures; they are not an unbiased estimate of overall task SR. No additional model-ranking or geometry experiments were launched as part of this ablation.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
