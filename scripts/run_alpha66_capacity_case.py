#!/usr/bin/env python3
"""One isolated alpha.66 capacity-sweep training run."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from adgi.induced_language_grounding import train_induced_language_model, _stratified_subset

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--size',type=int,required=True)
    ap.add_argument('--profile',choices=['base','extended'],default='base')
    ap.add_argument('--seed',type=int,default=1729)
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    source=json.loads((ROOT/'examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json').read_text(encoding='utf-8'))
    ds=dict(source)
    ds['training']=source['training'] if args.size == len(source['training']) else _stratified_subset(source['training'],args.size,seed=args.seed)
    ds['fixed_oov_reference_skeleton_ids']=sorted({r['skeleton_id'] for r in source['training'] if r.get('skeleton_id') is not None})
    ds['min_fixed_oov_unique_skeletons']=20
    start=time.time()
    model=train_induced_language_model(ds,epochs=1,feature_profile=args.profile)
    ev=model['evaluation']
    result={'size':args.size,'feature_profile':args.profile,'epochs':1,'seed':args.seed,
            'training_ids':model['training_ids'],'holdout_ids':model['holdout_ids'],
            'holdout_id_disjoint':not bool(set(model['training_ids'])&set(model['holdout_ids'])),
            'span_f1':ev['span_f1'],'exact_match':ev['exact_match'],
            'fixed_oov_span_f1':ev['fixed_oov_span_f1'],
            'fixed_oov_unique_skeletons':ev['fixed_oov_unique_skeletons'],
            'model_fingerprint':model['fingerprint'],'runtime_seconds':round(time.time()-start,3)}
    out=ROOT/args.output;out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('training_ids','holdout_ids')},ensure_ascii=False))
if __name__=='__main__':main()
