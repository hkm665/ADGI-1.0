#!/usr/bin/env python3
"""Isolated-process full-corpus learning-curve and feature-capacity sweep."""
from __future__ import annotations
import json, statistics, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CASE=ROOT/'scripts/run_alpha66_capacity_case.py'

def main():
    start=time.time(); outputs=[]
    jobs=[(3943,'base',20365156),(100,'base',20361213),(500,'base',20361713),
          (1000,'base',20362213),(2000,'base',20363213),
          (1000,'extended',20362213)]
    for size,profile,seed in jobs:
        name=f'n{size}_{profile}.json'; rel=f'artifacts/alpha66_capacity_cases/{name}'
        target=ROOT/rel
        if not target.exists():
            cmd=[sys.executable,str(CASE),'--size',str(size),'--profile',profile,'--seed',str(seed),'--output',rel]
            subprocess.run(cmd,cwd=ROOT,check=True)
        else:
            print(f"reusing completed isolated run: {rel}", flush=True)
        outputs.append(json.loads(target.read_text(encoding='utf-8')))
    learning=sorted((x for x in outputs if x['feature_profile']=='base'), key=lambda x:x['size'])
    curve=[{'training_count':x['size'],'span_f1':x['span_f1'],'exact_match':x['exact_match'],
            'fixed_oov_f1':x['fixed_oov_span_f1'],'repeats':1,'span_f1_sd':None,'fixed_oov_f1_sd':None}
           for x in learning]
    capacity=[{'training_count':x['size'],'feature_profile':x['feature_profile'],'epochs':x['epochs'],
               'span_f1':x['span_f1'],'exact_match':x['exact_match'],
               'fixed_oov_f1':x['fixed_oov_span_f1'],'model_fingerprint':x['model_fingerprint']}
              for x in sorted(outputs,key=lambda x:(x['size'],x['feature_profile'])) if x['size'] in (1000,3943)]
    source=json.loads((ROOT/'examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json').read_text(encoding='utf-8'))
    hold_by={r['id']:r for r in source['holdout']}
    report={'schema_version':1,'milestone':'ADGI 1.0-alpha.66',
            'dataset':{'path':'examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json',
                       'provenance':source.get('provenance'),'training_examples':len(source['training']),
                       'holdout_examples':len(source['holdout']),
                       'training_unique_skeletons':len({r['skeleton_id'] for r in source['training']}),
                       'fixed_oov_examples':len(source['fixed_oov_ids']),
                       'fixed_oov_unique_skeletons':len({hold_by[i]['skeleton_id'] for i in source['fixed_oov_ids']})},
            'protocol':{'holdout_fixed':True,'holdout_used_for_learning':False,'epochs':1,
                        'one_fresh_process_per_run':True,'training_holdout_id_disjoint':all(x['holdout_id_disjoint'] for x in outputs),
                        'learning_curve_repeats_per_size':1,'feature_capacity_sizes':[1000,3943],
                        'feature_capacity_profiles':['base','extended'],'3943_extended_profile_run':'not_run_due_to_high_runtime_in_this_execution'},
            'learning_curve':curve,'feature_capacity_comparison':capacity,'not_run':{'3943_extended':'Not completed in this execution because the extended-profile full-training run exceeded the available runtime window; no result is imputed.'},'runs':outputs,
            'training_runtime_seconds_sum':round(sum(x['runtime_seconds'] for x in outputs),3),
            'orchestration_runtime_seconds':round(time.time()-start,3),
            'limitations':['The derived corpus contains 3,943 unique training sentences and 980 unique holdout sentences; source data was programmatically generated and is not human-annotated.',
                           'One deterministic stratified sample per size; no variance estimate or confidence interval.',
                           'One epoch is used; this is not an optimal-training or convergence claim.',
                           'The 30 structural probes are previously inspected development data, not an untouched final test.',
                           'Results do not establish open-domain Chinese understanding or an ADGI ceiling.']}
    out=ROOT/'artifacts/alpha66_capacity_sweep.json';out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(out.relative_to(ROOT)),'learning_curve':curve,
                      'feature_capacity_comparison':capacity,'training_runtime_seconds_sum':report['training_runtime_seconds_sum']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
