"""Auditable multi-round loop for bounded affine discovery experiments.

This orchestrator joins alpha.30 feasible regions and alpha.31 design/assimilation.
It proposes experiments but never performs measurements or authenticates sources.
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from .active_experiment import design_next_observation, assimilate_observation
from .discovery import DiscoveryError, discover_affine_intervals


class ExperimentCycleError(ValueError):
    pass


def _now() -> str:
    return datetime.now().astimezone().isoformat()


def _stop_reason(region: dict[str, Any], proposals: list[dict[str, Any]], round_no: int,
                 max_rounds: int) -> tuple[str, str]:
    status = region.get('status')
    if status == 'no_feasible_parameter_set':
        return 'model_inconsistent_with_observations', 'No parameter pair satisfies all observations and the declared tolerance.'
    if status == 'unique_parameter_pair':
        return 'parameter_pair_identified_within_model', 'The feasible affine parameter region has collapsed to one pair; structural and real-world validity remain unproven.'
    if not proposals:
        return 'no_discriminating_candidate_in_declared_domain', 'No unobserved candidate in the declared finite domain separates feasible models.'
    if round_no >= max_rounds:
        return 'round_limit_reached', 'The configured experiment-round limit was reached.'
    return 'continue', 'More discriminating observations may be useful within the declared model and domain.'


def start_cycle(dataset: dict[str, Any], *, x_variable: str, tolerance: Any,
                domain_min: int, domain_max: int, max_rounds: int = 5,
                top_k: int = 5, output_unit: str = 'unspecified') -> dict[str, Any]:
    if type(max_rounds) is not int or not 1 <= max_rounds <= 100:
        raise ExperimentCycleError('max_rounds must be 1..100')
    if not isinstance(output_unit, str) or not output_unit.strip():
        raise ExperimentCycleError('output_unit must be a non-empty string')
    if not isinstance(dataset, dict):
        raise ExperimentCycleError('dataset must be an object')
    # Work on a deep JSON copy: the caller's source data is never mutated.
    source = json.loads(json.dumps(dataset))
    design = design_next_observation(source, x_variable, tolerance, domain_min, domain_max, top_k)
    region = discover_affine_intervals(source, x_variable, tolerance)
    proposals = design.get('proposals', [])
    stop, reason = _stop_reason(region, proposals, 0, max_rounds)
    return {
        'schema_version': 1, 'cycle_id': f"cycle-{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
        'created_at': _now(), 'status': stop, 'stop_reason': reason,
        'configuration': {'x_variable': x_variable, 'tolerance': str(Fraction(str(tolerance))),
                          'domain_min': domain_min, 'domain_max': domain_max,
                          'max_rounds': max_rounds, 'top_k': top_k, 'output_unit': output_unit},
        'dataset': source, 'rounds': [{'round': 1, 'created_at': _now(), 'design': design,
                                       'proposal_status': design.get('status')}],
        'observations': [], 'events': [{'sequence': 1, 'type': 'cycle_started', 'timestamp': _now(),
                                        'payload': {'initial_observation_count': len(source.get('observations', [])),
                                                    'region_status': region.get('status')}}],
        'evidence_quality': {'declared_actual_measurement_count': 0,
                             'independence_group_count': 0,
                             'source_authentication': 'not_performed'},
        'limitations': ['The cycle only operates on a single-variable affine model y=a*x+b.',
                        'The design domain is finite and integer-valued.',
                        'A caller-declared actual measurement is not source-authenticated.',
                        'Independence groups are metadata supplied by the caller, not independently established.',
                        'Stopping means the current bounded experiment has met a computational condition, not that a real-world law is proven.']
    }


def ingest_round_observation(cycle: dict[str, Any], observation: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(cycle, dict) or cycle.get('schema_version') != 1:
        raise ExperimentCycleError('unsupported experiment cycle')
    if cycle.get('status') != 'continue':
        raise ExperimentCycleError(f"cycle is not accepting observations: {cycle.get('status')}")
    required = ('id', 'x', 'value', 'unit', 'observed_at', 'source', 'method',
                'independence_group', 'record_ref', 'record_status')
    if not isinstance(observation, dict):
        raise ExperimentCycleError('observation must be an object')
    missing = [k for k in required if observation.get(k) is None or observation.get(k) == '' or observation.get(k) == []]
    if missing:
        raise ExperimentCycleError('missing observation fields: ' + ', '.join(missing))
    if observation['record_status'] != 'actual_measured':
        raise ExperimentCycleError("only record_status='actual_measured' can enter a cycle")
    for key in ('id', 'unit', 'observed_at', 'source', 'method', 'independence_group', 'record_ref'):
        if not isinstance(observation[key], str) or not observation[key].strip():
            raise ExperimentCycleError(f'{key} must be a non-empty string')
    try:
        datetime.fromisoformat(observation['observed_at'].replace('Z', '+00:00'))
        x_value, y_value = Fraction(str(observation['x'])), Fraction(str(observation['value']))
    except (ValueError, ZeroDivisionError, TypeError) as exc:
        raise ExperimentCycleError(f'invalid timestamp or rational measurement: {exc}') from exc
    if observation['unit'] != cycle['configuration']['output_unit']:
        raise ExperimentCycleError('observation unit differs from cycle output_unit; convert explicitly before ingestion')
    oid = observation['id']
    all_ids = {str(o.get('id')) for o in cycle['dataset'].get('observations', []) if isinstance(o, dict)}
    if oid in all_ids:
        raise ExperimentCycleError(f'duplicate observation id: {oid}')
    xvar = cycle['configuration']['x_variable']
    appended = {'id': oid, 'state': {xvar: str(x_value)}, 'value': str(y_value), 'source': observation['source']}
    updated_data = dict(cycle['dataset'])
    updated_data['observations'] = list(cycle['dataset'].get('observations', [])) + [appended]
    design = design_next_observation(updated_data, xvar, cycle['configuration']['tolerance'],
                                     cycle['configuration']['domain_min'], cycle['configuration']['domain_max'],
                                     cycle['configuration']['top_k'])
    region = discover_affine_intervals(updated_data, xvar, cycle['configuration']['tolerance'])
    round_no = len(cycle['rounds']) + 1
    stop, reason = _stop_reason(region, design.get('proposals', []), round_no - 1,
                                cycle['configuration']['max_rounds'])
    # Build a new cycle value; caller's object is not mutated on validation or calculation failure.
    result = json.loads(json.dumps(cycle))
    result['dataset'] = updated_data
    result['observations'].append({**observation, 'x': str(x_value), 'value': str(y_value),
                                   'quality_assessment': 'declared_actual_unverified_source',
                                   'source_authenticated': False})
    result['rounds'].append({'round': round_no, 'created_at': _now(), 'trigger_observation_id': oid,
                             'design': design, 'proposal_status': design.get('status')})
    result['status'], result['stop_reason'] = stop, reason
    groups = {o['independence_group'] for o in result['observations']}
    result['evidence_quality'] = {'declared_actual_measurement_count': len(result['observations']),
                                  'independence_group_count': len(groups),
                                  'independence_groups': sorted(groups),
                                  'source_authentication': 'not_performed',
                                  'warning': 'Different independence_group labels do not prove statistical independence.'}
    result['events'].append({'sequence': len(result['events']) + 1, 'type': 'observation_ingested',
                             'timestamp': _now(), 'payload': {'observation_id': oid,
                             'round': round_no, 'region_status': region.get('status'), 'cycle_status': stop}})
    return result


def main() -> None:
    p = argparse.ArgumentParser(description='ADGI multi-round experiment lifecycle')
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('start'); s.add_argument('dataset'); s.add_argument('--x-variable', required=True)
    s.add_argument('--tolerance', required=True); s.add_argument('--domain-min', type=int, required=True)
    s.add_argument('--domain-max', type=int, required=True); s.add_argument('--max-rounds', type=int, default=5)
    s.add_argument('--top-k', type=int, default=5); s.add_argument('--output-unit', default='unspecified')
    s.add_argument('--output', default='artifacts/alpha32_cycle.json')
    i = sub.add_parser('ingest'); i.add_argument('cycle'); i.add_argument('observation'); i.add_argument('--output', default='artifacts/alpha32_cycle.json')
    args = p.parse_args()
    if args.command == 'start':
        data = json.loads(Path(args.dataset).read_text(encoding='utf-8'))
        result = start_cycle(data, x_variable=args.x_variable, tolerance=args.tolerance,
                             domain_min=args.domain_min, domain_max=args.domain_max,
                             max_rounds=args.max_rounds, top_k=args.top_k, output_unit=args.output_unit)
    else:
        cycle = json.loads(Path(args.cycle).read_text(encoding='utf-8'))
        payload = json.loads(Path(args.observation).read_text(encoding='utf-8'))
        result = ingest_round_observation(cycle, payload.get('observation'))
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'round_count': len(result['rounds']),
                      'observation_count': len(result['observations']), 'stop_reason': result['stop_reason']}, ensure_ascii=False))

if __name__ == '__main__':
    main()
