"""Active observation design from exact affine feasible parameter regions.

The module proposes inputs in a caller-declared finite integer domain where
currently feasible affine parameter vertices disagree most. A proposal is a
simulation/design suggestion, never a real observation. External measurements
can be appended explicitly and the feasible region recomputed.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any
from fractions import Fraction
from .discovery import DiscoveryError, discover_affine_intervals, q


def design_next_observation(data: dict[str, Any], x_variable: str, tolerance: Any,
                            domain_min: int, domain_max: int, top_k: int = 5):
    if type(domain_min) is not int or type(domain_max) is not int or domain_min > domain_max:
        raise DiscoveryError('domain_min/domain_max must be ordered integers')
    if domain_max - domain_min > 10000:
        raise DiscoveryError('candidate domain is too large (maximum 10001 integer states)')
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise DiscoveryError('top_k must be 1..100')
    region = discover_affine_intervals(data, x_variable, tolerance)
    if region['status'] not in ('unique_parameter_pair', 'feasible_parameter_region'):
        return {'status': 'design_unavailable', 'region_status': region['status'],
                'region': region, 'proposals': [],
                'reason': 'A bounded non-empty affine feasible parameter region is required.'}
    vertices = region['feasible_vertices']
    if not vertices:
        return {'status': 'design_unavailable', 'region_status': region['status'],
                'region': region, 'proposals': [], 'reason': 'No feasible vertices were returned.'}
    observed = set()
    training_x = []
    holdout_ids = set(data.get('holdout_ids', []))
    for obs in data.get('observations', []):
        if isinstance(obs, dict):
            state = obs.get('state', obs.get('x', {}))
            if isinstance(state, dict) and x_variable in state:
                observed.add(q(state[x_variable]))
                if str(obs.get('id')) not in holdout_ids:
                    training_x.append(q(state[x_variable]))
    train_min = min(training_x) if training_x else None
    train_max = max(training_x) if training_x else None
    scored = []
    for x in range(domain_min, domain_max + 1):
        if q(x) in observed:
            continue
        preds = [q(v['slope']) * x + q(v['intercept']) for v in vertices]
        lo, hi = min(preds), max(preds)
        spread = hi - lo
        if spread == 0:
            continue
        outside = train_min is not None and (q(x) < train_min or q(x) > train_max)
        distance = (train_min - q(x) if q(x) < train_min else q(x) - train_max) if outside else Fraction(0)
        scored.append({'x': x, 'predicted_min': str(lo), 'predicted_max': str(hi),
                       'prediction_spread': str(spread), 'outside_training_range': outside,
                       'distance_from_training_range': str(distance),
                       'vertex_predictions': [str(p) for p in preds],
                       'distinct_vertex_prediction_count': len(set(preds))})
    scored.sort(key=lambda r: (-q(r['prediction_spread']), -r['distinct_vertex_prediction_count'], r['x']))
    proposals = scored[:top_k]
    return {'status': 'observation_proposals_found' if proposals else 'no_discriminating_candidate_in_domain',
            'variable': x_variable, 'model': 'y = a*x + b', 'tolerance': str(q(tolerance)),
            'candidate_domain': {'min': domain_min, 'max': domain_max, 'integer_only': True},
            'training_x_range': [str(train_min), str(train_max)] if training_x else None,
            'excluded_already_observed_x': sorted(str(x) for x in observed),
            'region_status': region['status'], 'feasible_vertex_count': len(vertices),
            'proposals': proposals,
            'selection_rule': 'maximum prediction spread across feasible-region vertices; tie-break by distinct vertex predictions then lower x',
            'evidence_status': 'design_heuristic_not_observation',
            'provenance': {'training_ids': region.get('training_ids', []),
                           'holdout_ids': region.get('holdout_ids', []),
                           'method': 'exact_affine_feasible_region_plus_finite_domain_prediction_spread'},
            'limitations': [
                'Candidate states are limited to the caller-declared finite integer domain.',
                'Prediction spread is a deterministic disagreement heuristic, not expected information gain or a probability.',
                'Proposals outside the training x range are extrapolations and should be treated as higher-risk experiments.',
                'Feasible-region vertices provide extrema for affine predictions at a fixed x; listed vertex predictions do not enumerate every feasible parameter pair.',
                'A proposal is not a measurement; an external actor must perform and source the observation.',
                'The affine model and fixed absolute tolerance are assumptions, not established causal laws.'
            ]}


def assimilate_observation(data: dict[str, Any], x_variable: str, x_value: Any,
                           y_value: Any, observation_id: str, source: str,
                           tolerance: Any):
    if not isinstance(observation_id, str) or not observation_id.strip():
        raise DiscoveryError('observation_id must be a non-empty string')
    if not isinstance(source, str) or not source.strip():
        raise DiscoveryError('source must be a non-empty provenance description')
    if not isinstance(data, dict) or not isinstance(data.get('variables'), list) or x_variable not in data['variables']:
        raise DiscoveryError('x_variable must be declared in dataset variables')
    observations = data.get('observations')
    if not isinstance(observations, list):
        raise DiscoveryError('dataset observations must be a list')
    existing_ids = {str(o.get('id')) for o in observations if isinstance(o, dict)}
    if observation_id in existing_ids:
        raise DiscoveryError('observation_id already exists')
    updated = dict(data)
    updated['observations'] = list(observations) + [{
        'id': observation_id, 'state': {x_variable: str(q(x_value))},
        'value': str(q(y_value)), 'source': source.strip()
    }]
    region = discover_affine_intervals(updated, x_variable, tolerance)
    return {'status': 'observation_assimilated', 'observation': updated['observations'][-1],
            'previous_observation_count': len(observations),
            'updated_observation_count': len(updated['observations']),
            'updated_dataset': updated, 'updated_region': region,
            'interpretation': 'The supplied observation was appended and the feasible region recomputed. Source authenticity is not independently verified.',
            'limitations': ['The caller-supplied source label is provenance metadata, not source authentication.',
                           'The new observation is treated as training evidence; it is not independently held out.',
                           'A resulting feasible region is conditional on the affine model and stated tolerance.']}


def main():
    p = argparse.ArgumentParser(description='ADGI active observation design and assimilation')
    sub = p.add_subparsers(dest='command', required=True)
    d = sub.add_parser('design'); d.add_argument('dataset'); d.add_argument('--x-variable'); d.add_argument('--tolerance', required=True)
    d.add_argument('--domain-min', type=int, required=True); d.add_argument('--domain-max', type=int, required=True)
    d.add_argument('--top-k', type=int, default=5); d.add_argument('--output', default='artifacts/alpha31_design.json')
    a = sub.add_parser('observe'); a.add_argument('dataset'); a.add_argument('--x-variable'); a.add_argument('--tolerance', required=True)
    a.add_argument('--x', required=True); a.add_argument('--y', required=True); a.add_argument('--id', required=True)
    a.add_argument('--source', required=True); a.add_argument('--output', default='artifacts/alpha31_assimilation.json')
    args = p.parse_args(); data = json.loads(Path(args.dataset).read_text(encoding='utf-8'))
    variable = args.x_variable or data.get('variables', [None])[0]
    if args.command == 'design':
        result = design_next_observation(data, variable, args.tolerance, args.domain_min, args.domain_max, args.top_k)
    else:
        result = assimilate_observation(data, variable, args.x, args.y, args.id, args.source, args.tolerance)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': result['status'], 'output': str(out),
                      'proposal_count': len(result.get('proposals', [])),
                      'updated_region_status': result.get('updated_region', {}).get('status')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
