"""Export all completed harder-task runs, including partial cells and failures."""
import argparse
import json
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'outputs/harder_reach_std01_20261201'
DEST = ROOT/'reports/harder_reach_std01_20261201'


def export():
    status=json.loads((SOURCE/'status.json').read_text())
    groups={}
    for p in sorted(SOURCE.glob('below_*/*/seed_*/trial_*/metrics.json')):
        m=json.loads(p.read_text())
        candidate=p.parents[3].name
        phase='confirmation' if m['seed']>=20 else 'screen'
        groups.setdefault((phase,candidate,m['model_size']),[]).append(m)
    table=[]
    for (phase,candidate,model),ms in sorted(groups.items()):
        table.append({'phase':phase,'candidate':candidate,'model':model,'n':len(ms),
                      'successes':sum(m['success'] for m in ms),'seeds':[m['seed'] for m in ms],
                      'mean_goal_cm':statistics.mean(m['final_distance_m']*100 for m in ms),
                      'median_goal_cm':statistics.median(m['final_distance_m']*100 for m in ms),
                      'mean_env_target_cm':statistics.mean(m['final_distance_target_m']*100 for m in ms),
                      'mean_wall_s':statistics.mean(m['trial_wall_s'] for m in ms),
                      'total_minutes':sum(m['trial_wall_s'] for m in ms)/60})
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'summary.json').write_text(json.dumps({'status':status,'cells':table},indent=2)+'\n')
    lines=['# Harder ObstacleReach results','',f"Study phase: **{status['phase']}**; running: **{status['running']}**.",'',
           'All runs use initial std0.1 m, N256, MSAA0, eight actions, horizon2 and left/right view weights1/0. Distances include task failures.',
           '', '| Phase | Endpoint below top | Model | Success | Mean goal error | Median goal error | Mean env-target error | Mean episode | Total |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in table:
        lines.append(f"| {r['phase']} | {r['candidate']} | {r['model']} | {r['successes']}/{r['n']} | {r['mean_goal_cm']:.2f} cm | {r['median_goal_cm']:.2f} cm | {r['mean_env_target_cm']:.2f} cm | {r['mean_wall_s']:.1f} s | {r['total_minutes']:.2f} min |")
    lines += ['', 'Screening uses development seeds10,16; confirmation uses unused seeds20–22. '
              'The screen selects a candidate; it is not independent evidence for a scaling claim. '
              'Report confirmation separately. Checkpoint training duration differs: 100M150k versus1B300k.',
              '', 'See [protocol and methodology](README.md) and [machine-readable summary](summary.json).']
    (DEST/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return status


def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');a=p.parse_args()
    while not (SOURCE/'status.json').exists():
        time.sleep(1)
    while True:
        status=export()
        if not a.watch or not status['running']:
            break
        time.sleep(30)


if __name__=='__main__':
    main()
