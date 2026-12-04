#!/usr/bin/env python3
"""Aggregate canonical runs without turning missing/scientific evidence into a passed gate."""
import argparse
import csv
import json
from pathlib import Path
from loopdit.storage.layout import atomic_json, exclusive_lock, read_json, read_jsonl, validate_manifest, validate_eval_summary, component

def collect_results(root,campaign,studies=None):
    base=Path(root)/component(campaign);index=base/'index';index.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted(base.glob('*/*/seed_*/run_manifest.json')):
        m=validate_manifest(read_json(path));metrics=read_jsonl(path.parent/'train_metrics.jsonl')
        evaluations=[validate_eval_summary(read_json(p)) for p in sorted(path.parent.glob('eval/*/eval_summary.json'))]
        rows.append(dict(m,run_id='/'.join(path.parent.relative_to(base).parts),last_metrics=metrics[-1] if metrics else {},metrics_by_step={int(x['step']):x for x in metrics if 'step' in x},evaluations=evaluations))
    (index/'runs_summary.jsonl').write_text(''.join(json.dumps({k:v for k,v in r.items() if k!='metrics_by_step'})+'\n' for r in rows))
    fields=['campaign_id','wave_id','arm_id','seed','status','step','loss_total','eval_label','preset','K','fid','sfid','precision','recall']
    with (index/'results_table.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:
            eval_pairs=[(e['preset'], e['checkpoint_step'], v) for e in r['evaluations'] for v in e['records']]
            if not eval_pairs:
                out={k:r.get(k) for k in fields[:5]}
                out.update({k:r['last_metrics'].get(k) for k in ('step','loss_total')})
                writer.writerow(out)
                continue
            for eval_label, ckpt_step, rec in eval_pairs:
                step_metric=r['metrics_by_step'].get(int(ckpt_step),{})
                out={k:r.get(k) for k in fields[:5]}
                out['step']=int(ckpt_step)
                out['loss_total']=step_metric.get('loss_total')
                out['eval_label']=eval_label
                out.update({k:rec.get(k) for k in ('preset','K')})
                out.update({k:rec.get('metrics',{}).get(k) for k in fields[-4:]})
                writer.writerow(out)
    gates_file=index/'wave_gates.json'
    with exclusive_lock(gates_file.with_suffix('.lock'), blocking=True):
        gates=read_json(gates_file,{})
        for wave in set(r['wave_id'] for r in rows):
            gate=gates.setdefault(wave,{'status':'pending'})
            gate['observed_runs']=sum(r['wave_id']==wave for r in rows)
            gate['completed_runs']=sum(r['wave_id']==wave and r['status']=='completed' for r in rows)
        atomic_json(gates_file,gates)
    if studies:
        studies=Path(studies);dest=studies/component(campaign);dest.mkdir(parents=True,exist_ok=True)
        (dest/'runs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        entries=[r for r in read_jsonl(studies/'index.jsonl') if r['study_id']!=campaign]
        entries.append(dict(study_id=campaign,title=campaign,status='campaign'))
        (studies/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in entries))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs-root',type=Path,default=Path('runs'));p.add_argument('--campaign',default='progressive_16gpu');p.add_argument('--export-studies',type=Path)
    a=p.parse_args();print(f'Collected {len(collect_results(a.runs_root,a.campaign,a.export_studies))} runs')

if __name__=='__main__':main()
