#!/usr/bin/env python3
"""Run alpha.65 controlled feature-capacity and structural-probe experiments."""
from __future__ import annotations
import argparse, json, sys, time, gc
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from adgi.induced_language_grounding import (train_induced_language_model,
    evaluate_structural_probe, interpret_with_induced_model, _stratified_subset)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=1)
    ap.add_argument('--ablation-training-count',type=int,default=1000)
    ap.add_argument('--output',default='artifacts/alpha65_experiment_report.json')
    args=ap.parse_args()
    ds_path=ROOT/'examples/language_grounding_zh/alpha65_5000_dataset.json'
    probe_path=ROOT/'examples/language_grounding_zh/alpha65_structural_probe_30.json'
    dataset=json.loads(ds_path.read_text(encoding='utf-8'))
    probe=json.loads(probe_path.read_text(encoding='utf-8'))
    dataset['min_fixed_oov_unique_skeletons']=20
    hold_by_id={r['id']:r for r in dataset['holdout']}
    fixed_skeletons={hold_by_id[x]['skeleton_id'] for x in dataset['fixed_oov_ids']}
    if len(dataset['fixed_oov_ids'])!=70 or len(fixed_skeletons)<20:
        raise SystemExit('fixed structural-OOV probe failed the 70-row / 20-unique-skeleton gate')
    full_training_count=len(dataset['training'])
    full_training_skeletons=sorted({r['skeleton_id'] for r in dataset['training'] if r.get('skeleton_id') is not None})
    dataset['fixed_oov_reference_skeleton_ids']=full_training_skeletons
    if args.ablation_training_count<1 or args.ablation_training_count>full_training_count:
        raise SystemExit('ablation training count is outside available training corpus')
    dataset['training']=_stratified_subset(dataset['training'],args.ablation_training_count,seed=20261213)
    results={}
    neg_diagnostics=[]
    for profile in ('base','extended'):
        start=time.time()
        model=train_induced_language_model(dataset,epochs=args.epochs,feature_profile=profile)
        probe_result=evaluate_structural_probe(model,probe)
        e=model['evaluation']
        results[profile]={
            'feature_profile':profile,'feature_count':model['feature_count'],
            'epochs':args.epochs,'training_count':model['training_count'],
            'fingerprint':model['fingerprint'],
            'fixed_oov_examples':e['fixed_oov_examples'],
            'fixed_oov_unique_skeletons':e['fixed_oov_unique_skeletons'],
            'fixed_oov_min_unique_skeletons':e['fixed_oov_min_unique_skeletons'],
            'fixed_oov_span_f1':e['fixed_oov_span_f1'],
            'observed_skeleton_oov_span_f1':e['observed_skeleton_oov_span_f1'],
            'holdout_span_f1':e['span_f1'],'holdout_exact_match':e['exact_match'],
            'character_oov_span_f1':e['oov_span_f1'],
            'structural_probe':probe_result,
            'runtime_seconds':round(time.time()-start,3)}
        if profile=='base':
            # Four deterministic negative/absence cases from the fixed holdout; no labels are changed.
            neg_rows=[r for r in dataset['holdout'] if any(x in r['text'] for x in ('不','没'))][:4]
            for row in neg_rows:
                out=interpret_with_induced_model(row['text'],model)
                neg_diagnostics.append({'id':row['id'],'text':row['text'],'status':out['status'],
                                        'gold_spans':row['spans'],'candidate_spans':out['candidate_spans'],
                                        'confidence':out['confidence'],'diagnostics':out['diagnostics']})
        del model
        gc.collect()
    report={
        'schema_version':1,'milestone':'ADGI 1.0-alpha.65',
        'dataset':{'path':str(ds_path.relative_to(ROOT)),'provenance':dataset.get('provenance'),
                   'available_training_examples':full_training_count,'ablation_training_examples':len(dataset['training']),'holdout_examples':len(dataset['holdout']),
                   'available_training_unique_skeletons':len(full_training_skeletons),
                   'ablation_training_unique_skeletons':len({r['skeleton_id'] for r in dataset['training']}),
                   'fixed_oov_examples':len(dataset['fixed_oov_ids']),
                   'fixed_oov_unique_skeletons':len(fixed_skeletons),
                   'fixed_oov_min_unique_skeletons':20,
                   'training_holdout_ids_disjoint':not ({r['id'] for r in dataset['training']} & {r['id'] for r in dataset['holdout']}),
                   'fixed_oov_skeletons_disjoint_from_full_training_pool':not (fixed_skeletons & {r['skeleton_id'] for r in dataset['training']})},
        'feature_ablation':{'controlled':True,'same_training_ids':True,'same_holdout_ids':True,
                            'same_epochs':True,'profiles':results,
                            'interpretation':'12-feature baseline vs 30-feature generic character-context model; same deterministic 1,000-row stratified subset and same 1,000-row holdout; no POS tags, lexicon, or pretrained model injected.'},
        'negation_error_diagnostics':{'cases':neg_diagnostics,
            'score_warning':'Path scores and feature contributions are raw perceptron quantities, not probabilities or causal explanations.'},
        'not_run':{'independent_pos_ablation':'No independent POS annotations/tagger supplied; no POS feature result is fabricated.',
                   'nested_tree_evaluation':'The 30-item gold is flat non-overlapping spans, not parent-child parse trees; nested-structure accuracy is not measurable from it.',
                   'untouched_final_test':'The 30-item probe has been inspected in prior analysis and is treated as a development diagnostic, not an unbiased final test.'},
        'conclusion_limits':['Feature-profile comparison measures only this character-level perceptron on this supplied synthetic corpus.',
                             'A higher 30-feature score would not establish natural-language understanding or recursive syntax.',
                             'The corpus provenance is programmatically generated and is not human-annotated.',
                             'The fixed OOV set has 70 examples but only the reported number of unique skeletons; it is not a broad natural-language benchmark.']}
    out=ROOT/args.output
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(out),'base':{k:results['base'][k] for k in ('holdout_span_f1','fixed_oov_span_f1','structural_probe')},
                      'extended':{k:results['extended'][k] for k in ('holdout_span_f1','fixed_oov_span_f1','structural_probe')},
                      'fixed_oov_unique_skeletons':len(fixed_skeletons),'negation_cases':len(neg_diagnostics)},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
