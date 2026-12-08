"""Track the fresh branch baseline against the user's reported Michal numbers."""
import json
from pathlib import Path
import statistics
import time

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'outputs/michal_confirmation_20261201/1b_n256_msaa0'
OUT=ROOT/'reports/michal_confirmation_20261201'


def main():
    OUT.mkdir(exist_ok=True)
    while True:
        ms=[json.loads(p.read_text()) for p in sorted(RUN.glob('trial_*/metrics.json'))]
        failures=[str(p) for p in RUN.glob('trial_*/failure.json') if not p.with_name('metrics.json').exists()]
        data={'completed':len(ms),'planned':10,'failures':failures,
              'reference_provenance':'User-reported Michal baseline; exact command/render setting not yet supplied',
              'michal_reported':{'successes':7,'episodes':10,'mean_goal_cm':5.,'mean_planning_s':149.,'mean_episode_s':244.},
              'our_config':json.loads((RUN/'config.json').read_text())}
        if ms:
            data['ours']={'successes':sum(m['success'] for m in ms),'episodes':len(ms),
                          'mean_goal_cm':statistics.mean(m['final_distance_m']*100 for m in ms),
                          'mean_env_target_cm':statistics.mean(m['final_distance_target_m']*100 for m in ms),
                          'mean_planning_s':statistics.mean(m['planning_latency_total_s'] for m in ms),
                          'mean_episode_s':statistics.mean(m['trial_wall_s'] for m in ms),
                          'total_minutes':sum(m['trial_wall_s'] for m in ms)/60}
        (OUT/'summary.json').write_text(json.dumps(data,indent=2)+'\n')
        lines=['# Fresh1B/N256 branch confirmation','',
               f"Completed **{len(ms)}/10** episodes. Incomplete cells are preliminary.",'',
               'Our branch commit95949b2, frozen in an isolated checkout; seeds10–19, CoffeeMachine,5cm-below-top endpoints, '
               'left-to-right, std0.07, MSAA0, horizon2/eight actions, FP16+Sage. Ordinary CEM; no cascade/surrogate.',
               '', 'Michal reference numbers are user-reported; his actual run config remains unverified. '
               'Goal distances are interpreted as centimetres; planning and episode times as mean seconds per episode.',
               '', '| Run | Success | Mean goal error | Mean planning | Mean episode |',
               '|---|---:|---:|---:|---:|', '| Michal (reported) |7/10|5.00cm|149s|244s|']
        if ms:
            x=data['ours'];lines.append(f"| Our fresh run |{x['successes']}/{x['episodes']}|{x['mean_goal_cm']:.2f}cm|{x['mean_planning_s']:.1f}s|{x['mean_episode_s']:.1f}s|")
        lines+=['','Previous reproducible runs on our branch scored8/10 in both passes,6.15cm mean goal error, '
                '120–121s mean planning and207–208s mean episode time. '
                'One success difference in ten episodes does not establish a reliable quality difference; '
                'exact comparability requires matched task, seeds, rendering, checkpoint and hardware/load.']
        (OUT/'README.md').write_text('\n'.join(lines)+'\n')
        concurrent=RUN.parent/'concurrency.json'
        small_dir=RUN.parent/'22m_n256_msaa0'
        small=[json.loads(p.read_text()) for p in sorted(small_dir.glob('trial_*/metrics.json'))]
        if concurrent.exists():
            data['concurrency']=json.loads(concurrent.read_text())
            lines+=['','**Concurrent timing:** the user requested22M and1B in parallel on the same GPU. '
                    'Times from overlapping episodes include contention and are not isolated performance measurements. '
                    'The first1B episode completed before22M started.']
        if small:
            x={'episodes':len(small),'successes':sum(m['success'] for m in small),
               'mean_goal_cm':statistics.mean(m['final_distance_m']*100 for m in small),
               'mean_env_target_cm':statistics.mean(m['final_distance_target_m']*100 for m in small),
               'mean_planning_s':statistics.mean(m['planning_latency_total_s'] for m in small),
               'mean_episode_s':statistics.mean(m['trial_wall_s'] for m in small)}
            data['22m']=x
            lines+=['',f"22M/N256: **{x['successes']}/{x['episodes']}** successful; mean goal error **{x['mean_goal_cm']:.2f}cm**, "
                    f"mean environment-target error **{x['mean_env_target_cm']:.2f}cm**, planning **{x['mean_planning_s']:.1f}s**, "
                    f"episode **{x['mean_episode_s']:.1f}s**. Same task/planner config;22M checkpoint150k versus1B300k."]
        (OUT/'summary.json').write_text(json.dumps(data,indent=2)+'\n')
        (OUT/'README.md').write_text('\n'.join(lines)+'\n')
        if (len(ms)==10 and (not small_dir.exists() or len(small)==10)) or failures:break
        time.sleep(30)


if __name__=='__main__':main()
