"""Keep the fixed9cm comparison report current, including paired outcomes."""
import json
import time
from . import harder_report as report

report.SOURCE=report.ROOT/'outputs/reach_9cm_comparison_20261201'
report.DEST=report.ROOT/'reports/reach_9cm_comparison_20261201'


def main():
    while not (report.SOURCE/'status.json').exists():time.sleep(1)
    while True:
        status=report.export()
        file=report.DEST/'RESULTS.md'
        text=file.read_text().replace('# Harder ObstacleReach results','# Fixed9cm ObstacleReach: 100M versus1B')
        text=text.replace('All runs use N256','All runs use initial std0.1m and std momentum0.3, N256')
        text=text.replace('Screening uses development seeds10,16,19; confirmation uses unused seeds20–24. The screen selects a candidate; it is not independent evidence for a scaling claim. Report confirmation separately.',
                          'This fixed-geometry comparison uses eight unused seed pairs20–27. The9cm geometry was nominated after earlier development tests with std0.07; those results are not pooled here. Partial cells are preliminary. More seeds are needed to establish a reliable scaling effect.')
        rows={}
        for p in report.SOURCE.glob('below_09/*/seed_*/trial_*/metrics.json'):
            m=json.loads(p.read_text());rows.setdefault(m['seed'],{})[m['model_size']]=m
        pairs=[]
        for seed,models in sorted(rows.items()):
            if set(models)!={'100m','1b'}:continue
            small,large=models['100m'],models['1b']
            pairs.append({'seed':seed,'100m_success':small['success'],'1b_success':large['success'],
                          '100m_final_cm':small['final_distance_m']*100,'1b_final_cm':large['final_distance_m']*100})
        (report.DEST/'paired_outcomes.json').write_text(json.dumps(pairs,indent=2)+'\n')
        if pairs:
            wins=sum(p['1b_success'] and not p['100m_success'] for p in pairs)
            losses=sum(p['100m_success'] and not p['1b_success'] for p in pairs)
            text+=f'\nCompleted pairs: **{len(pairs)}**. Only1B succeeded: **{wins}**; only100M succeeded: **{losses}**.\n'
        file.write_text(text)
        if not status['running']:break
        time.sleep(30)


if __name__=='__main__':main()
