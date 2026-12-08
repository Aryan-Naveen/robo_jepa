"""User-requested fixed-geometry comparison on eight unused seed pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from . import harder_reach_std01 as engine


def main():
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);a=p.parse_args()
    if a.wait_pid:
        proc=Path(f'/proc/{a.wait_pid}/stat')
        while proc.exists():
            try:
                if proc.read_text().split()[2]=='Z':break
            except FileNotFoundError:
                break
            time.sleep(1)
    engine.PORT='7480'
    engine.MASTER_PORT='29701'
    engine.INIT_STD='0.07'
    engine.OUT=engine.ROOT/'outputs/reach_9cm_std007_20261201'
    engine.OUT.mkdir(parents=True,exist_ok=True)
    seeds=[20,21]
    engine.write('protocol.json',{'task':'obstacle_reach','endpoint_below_top_m':.09,
        'models':['100m','1b'],'seeds':seeds,'samples':256,'initial_std_m':.07,'std_momentum':.3,
        'render_samples':0,'horizon':2,'actions':8,'success':'final goal-image-pose error <=5cm',
        'selection':'Fixed9cm geometry requested by user after development screening at std0.07; Paired std ablation: rerun seeds20,21 with0.07; compare against existing0.1 results on identical scenes.',
        'deadline':'2026-12-01T21:18:14+00:00','budget_rule':'Start a new pair only with at least360 seconds before deadline; report incomplete coverage explicitly.',
        'training_steps':{'100m':150000,'1b':300000},
        'helper_sha256':hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest()})
    rows=[]
    try:
        for seed in seeds:
            if time.time()+360>engine.DEADLINE:
                engine.write('status.json',{'running':False,'phase':'budget_exhausted','completed_pairs':len(rows)//2});return
            result=engine.pair('below_09',seed,'confirmation')
            if result is None:
                engine.write('status.json',{'running':False,'phase':'budget_exhausted','completed_pairs':len(rows)//2});return
            rows.extend(result);engine.write('results.json',rows)
    except BaseException as exc:
        engine.write('status.json',{'running':False,'phase':'interrupted_or_error','error':str(exc),'completed_pairs':len(rows)//2})
        raise
    engine.write('status.json',{'running':False,'phase':'complete','completed_pairs':len(rows)//2})


if __name__=='__main__':
    main()
