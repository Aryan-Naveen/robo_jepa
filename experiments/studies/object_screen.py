"""Small paired obstacle-shape screen within the remaining original budget."""
import json
from pathlib import Path
import statistics
import time

from . import harder_reach_std01 as engine


def report(rows, status):
    dest=engine.ROOT/'reports/object_screen_20261201';dest.mkdir(exist_ok=True)
    (dest/'results.json').write_text(json.dumps({'status':status,'episodes':rows},indent=2)+'\n')
    lines=['# Obstacle-object exploratory screen','',f'Status: {status}.','',
           'Both models: N256, initial std0.07m, std momentum0.3, MSAA0, horizon2, eight actions. '
           'Endpoints5cm below object top, clearance3cm, left-to-right. Toaster distance band20–35cm; '
           'StandMixer20–45cm because its width makes the35cm cap infeasible. '
           'Success is final goal-image-pose error ≤5cm. Training steps differ:100M150k,1B300k.','',
           '| Object | Model | Seeds | Success | Mean goal error | Mean env-target error | Mean time |',
           '|---|---|---|---:|---:|---:|---:|']
    for obj in ['Toaster','StandMixer']:
        for model in ['100m','1b']:
            rs=[r for r in rows if r['candidate']==obj and r['model']==model]
            if rs:lines.append(f"| {obj} | {model} | {','.join(str(r['seed']) for r in rs)} | {sum(r['success'] for r in rs)}/{len(rs)} | {statistics.mean(r['final_cm'] for r in rs):.2f}cm | {statistics.mean(r['env_target_cm'] for r in rs):.2f}cm | {statistics.mean(r['wall_s'] for r in rs):.1f}s |")
    lines+=['','One-seed screens cannot establish a reliable model advantage. No seed substitution or failure exclusion. '
            'If1B succeeds, the most promising object may receive seed21 as exploratory follow-up; '
            'a broader independent evaluation would still be needed.']
    (dest/'README.md').write_text('\n'.join(lines)+'\n')


def main():
    engine.OUT=engine.ROOT/'outputs/object_screen_20261201'
    engine.PORT='7490';engine.MASTER_PORT='29711';engine.INIT_STD='0.07'
    engine.CANDIDATES={'Toaster':.05,'StandMixer':.05}
    engine.write('protocol.json',{'screen_seed':20,'followup_seed':21,'objects':['Toaster','StandMixer'],
        'settings':'N256,std0.07,momentum0.3,MSAA0,H2,8actions,left_to_right,below_top0.05,clearance0.03',
        'max_distance_m':{'Toaster':.35,'StandMixer':.45},
        'selection':'Only consider objects where1B succeeds on seed20; prioritize success gap then lower1B error. Follow up best object on seed21 if budget permits. Exploratory, no broad SR claim.',
        'deadline':'2026-12-01T21:18:14+00:00'})
    rows=[]
    def pair(obj,seed):
        if time.time()+350>engine.DEADLINE:return None
        engine.EXTRA_FLAGS=['--obstacle-class',obj,'--reach-max-distance','0.45' if obj=='StandMixer' else '0.35']
        return engine.pair(obj,seed,'object_screen')
    try:
        for obj in ['Toaster','StandMixer']:
            result=pair(obj,20)
            if not result:break
            rows.extend(result);engine.write('results.json',rows);report(rows,'screening')
        candidates=[]
        for obj in ['Toaster','StandMixer']:
            ss=[r for r in rows if r['candidate']==obj and r['model']=='100m']
            ll=[r for r in rows if r['candidate']==obj and r['model']=='1b']
            if ss and ll and ll[0]['success']:
                candidates.append(((int(ll[0]['success'])-int(ss[0]['success']),-ll[0]['final_cm']),obj))
        chosen=max(candidates)[1] if candidates else None
        engine.write('selection.json',{'chosen_for_exploratory_followup':chosen})
        if chosen:
            result=pair(chosen,21)
            if result:rows.extend(result);engine.write('results.json',rows)
        engine.write('status.json',{'running':False,'phase':'finished','episodes':len(rows),'followup_object':chosen})
        report(rows,'finished; coverage limited by original budget')
    except BaseException as exc:
        engine.write('status.json',{'running':False,'phase':'error','error':str(exc)})
        report(rows,f'incomplete: {exc}')
        raise


if __name__=='__main__':main()
