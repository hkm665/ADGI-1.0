"""Exact-rational empirical law discovery with generated symbolic features.

This is a bounded symbolic-regression experiment, not open-ended theorem discovery.
"""
from __future__ import annotations
import argparse, itertools, json, hashlib, math
from fractions import Fraction
from pathlib import Path
from typing import Any

from .experiment_protocol import build_split_manifest, freeze_experiment, unseal_sealed_test

class DiscoveryError(ValueError): pass

def q(v: Any) -> Fraction:
    if isinstance(v, bool): raise DiscoveryError('boolean is not a numeric observation')
    if isinstance(v, Fraction): return v
    if isinstance(v, (int, float, str)):
        try: return Fraction(str(v))
        except (ValueError, ZeroDivisionError): pass
    raise DiscoveryError(f'invalid rational value: {v!r}')

def rref(rows: list[list[Fraction]], nvars: int):
    a=[r[:] for r in rows]; piv=[]; r=0
    for c in range(nvars):
        p=next((i for i in range(r,len(a)) if a[i][c]),None)
        if p is None: continue
        a[r],a[p]=a[p],a[r]; d=a[r][c]; a[r]=[x/d for x in a[r]]
        for i in range(len(a)):
            if i!=r and a[i][c]:
                k=a[i][c]; a[i]=[x-k*y for x,y in zip(a[i],a[r])]
        piv.append(c); r+=1
        if r==len(a): break
    return a,piv

def _dataset(data):
    if not isinstance(data,dict): raise DiscoveryError('dataset must be an object')
    vs=data.get('variables'); obs=data.get('observations')
    if not isinstance(vs,list) or not vs or len(set(vs))!=len(vs) or not all(isinstance(x,str) and x for x in vs): raise DiscoveryError('variables must be unique non-empty strings')
    if not isinstance(obs,list) or len(obs)<2: raise DiscoveryError('at least two observations required')
    parsed=[]; ids=set()
    for i,o in enumerate(obs):
        if not isinstance(o,dict): raise DiscoveryError(f'observations[{i}] must be object')
        oid=o.get('id',f'o{i+1}'); st=o.get('state')
        if oid in ids or not isinstance(oid,str): raise DiscoveryError('observation ids must be unique strings')
        if not isinstance(st,dict) or set(st)!=set(vs): raise DiscoveryError(f'{oid}: state keys must equal variables')
        parsed.append({'id':oid,'x':{v:q(st[v]) for v in vs},'y':q(o.get('value')),'source':str(o.get('source','unspecified'))}); ids.add(oid)
    hold=set(data.get('holdout_ids',[]))
    if not hold <= ids: raise DiscoveryError('holdout_ids contain unknown observation id')
    train=[o for o in parsed if o['id'] not in hold]
    if len(train)<2: raise DiscoveryError('at least two training observations required')
    return vs,parsed,train,[o for o in parsed if o['id'] in hold]

def generate_features(variables, max_depth=2):
    """Generate bounded rational monomials/ratios; expression trees are explicit."""
    feats={}
    def add(name,fn,cost): feats.setdefault(name,(fn,cost))
    for v in variables:
        add(v,lambda s,v=v:s[v],1)
        add(f'({v})^2',lambda s,v=v:s[v]**2,2)
        add(f'1/({v})',lambda s,v=v:Fraction(1,s[v]),3)
        add(f'1/({v})^2',lambda s,v=v:Fraction(1,s[v]**2),4)
        if max_depth>=2: add(f'({v})^3',lambda s,v=v:s[v]**3,3)
    for a,b in itertools.combinations(variables,2):
        add(f'({a})*({b})',lambda s,a=a,b=b:s[a]*s[b],2)
        add(f'({a})/({b})',lambda s,a=a,b=b:s[a]/s[b],3)
        add(f'({b})/({a})',lambda s,a=a,b=b:s[b]/s[a],3)
    if max_depth>=2:
        for a,b,c in itertools.permutations(variables,3):
            add(f'({a})*({b})/({c})',lambda s,a=a,b=b,c=c:s[a]*s[b]/s[c],4)
    return feats

def discover(data: dict[str,Any], max_features=3, max_candidates=3000, max_depth=2):
    vs,all_obs,train,hold=_dataset(data)
    if type(max_features)!=int or not 1<=max_features<=5: raise DiscoveryError('max_features must be 1..5')
    if type(max_candidates)!=int or not 1<=max_candidates<=20000: raise DiscoveryError('max_candidates must be 1..20000')
    if type(max_depth)!=int or not 1<=max_depth<=2: raise DiscoveryError('max_depth must be 1 or 2')
    feats=generate_features(vs,max_depth)
    # Remove undefined features and duplicate columns on the training observations.
    columns=[]; names=[]; costs=[]; signatures=set()
    for name,(fn,cost) in feats.items():
        try: col=tuple(fn(o['x']) for o in train)
        except (ZeroDivisionError, OverflowError): continue
        if col in signatures: continue
        signatures.add(col); columns.append(col); names.append(name); costs.append(cost)
    results=[]; rejected=[]; tested=0
    # Include intercept as a feature, and enumerate subsets of generated terms.
    # Count only subsets actually evaluated; do not report the first over-budget
    # subset as if it had been tested.
    candidate_space_size = sum(
        math.comb(len(columns), k) for k in range(0, min(max_features, len(columns)) + 1)
    )
    candidate_limit_reached = False
    for k in range(0,min(max_features,len(columns))+1):
        for ix in itertools.combinations(range(len(columns)),k):
            if tested >= max_candidates:
                candidate_limit_reached = True
                break
            tested += 1
            fs=[columns[j] for j in ix]+[tuple(Fraction(1) for _ in train)]
            fnames=[names[j] for j in ix]+['1']; n=len(fs)
            mat=[[fs[j][i] for j in range(n)] for i in range(len(train))]
            rr,piv=rref([row+[train[i]['y']] for i,row in enumerate(mat)],n)
            if any(all(z==0 for z in row[:n]) and row[n]!=0 for row in rr):
                rejected.append({'features':fnames,'reason':'inconsistent'}); continue
            rank=sum(p<n for p in piv); free=n-rank
            if free:
                results.append({'features':fnames,'status':'underdetermined','rank':rank,'parameter_count':n,'free_parameters':free,'training_count':len(train),'redundancy':len(train)-rank})
                continue
            coeff=[Fraction(0)]*n
            for ri,p in enumerate(piv):
                if p<n: coeff[p]=rr[ri][n]
            # Independent direct replay of every training point.
            if any(sum(coeff[j]*fs[j][i] for j in range(n))!=train[i]['y'] for i in range(len(train))):
                rejected.append({'features':fnames,'reason':'independent_replay_failed'}); continue
            pred=[]; failures=[]
            for o in hold:
                try: y=sum(coeff[j]*(feats[fnames[j]][0](o['x']) if fnames[j]!='1' else 1) for j in range(n))
                except (ZeroDivisionError, KeyError): y=None
                pred.append({'id':o['id'],'predicted':str(y) if y is not None else None,'observed':str(o['y']),'match':y==o['y']})
                if y!=o['y']: failures.append(o['id'])
            ident='unique_with_redundancy' if len(train)>rank else 'degenerate_fit_no_residual_dof'
            results.append({'features':fnames,'coefficients':{fnames[j]:str(coeff[j]) for j in range(n)},'status':ident,'rank':rank,'parameter_count':n,'free_parameters':0,'training_count':len(train),'redundancy':len(train)-rank,'holdout':pred,'holdout_pass':not failures,'complexity':sum(costs[j] for j in ix)+k+1})
        if candidate_limit_reached: break
    reliable=[x for x in results if x['status']=='unique_with_redundancy' and x.get('holdout_pass',True)]
    reliable.sort(key=lambda x:(x['complexity'],x['parameter_count'],tuple(x['features'])))
    status='discovery_found' if reliable else ('only_degenerate_or_underdetermined_fits' if results else 'no_consistent_candidate')
    return {'status':status,'variables':vs,'generated_feature_count':len(columns),'candidate_count':tested,'candidate_space_size':candidate_space_size,'candidate_limit_reached':candidate_limit_reached,'search_complete':not candidate_limit_reached,'reliable_candidate_count':len(reliable),'returned_candidate_count':min(len(reliable),50),'candidate_manifest_limit':50,'candidate_manifest_truncated':len(reliable)>50,'candidate_manifest_complete':(not candidate_limit_reached and len(reliable)<=50),'results':reliable[:50],'non_identifiable':[x for x in results if x['status']!='unique_with_redundancy'][:50],'rejected_count':len(rejected),'grammar':{'max_depth':max_depth,'features':names,'intercept':True},'provenance':{'training_ids':[o['id'] for o in train],'holdout_ids':[o['id'] for o in hold],'sources':sorted({o['source'] for o in all_obs})},'limitations':['Exact rational fit only; noisy observations are not tolerated.','Generated feature grammar is bounded and not open-ended symbolic regression.','A unique fit with zero residual degrees of freedom is marked degenerate, not reliable discovery.','Holdout success is finite-sample evidence, not proof of a universal law or causality.','Feature selection is combinatorial and subject to an explicit candidate cap.']}

def discover_piecewise(data: dict[str,Any], x_variable: str, min_points=2):
    """Minimum-segment exact piecewise-affine fit via dynamic programming."""
    vs,all_obs,obs,hold= _dataset(data)
    if len(vs)!=1 or x_variable not in vs: raise DiscoveryError('piecewise mode requires exactly one declared variable')
    if type(min_points)!=int or min_points<2: raise DiscoveryError('min_points must be >= 2')
    rows=sorted(obs,key=lambda o:o['x'][x_variable])
    if len({o['x'][x_variable] for o in rows})!=len(rows): raise DiscoveryError('piecewise x values must be unique')
    n=len(rows); seg={}
    for i in range(n):
        for j in range(i+min_points,n+1):
            part=rows[i:j]
            x1,y1=part[0]['x'][x_variable],part[0]['y']; x2,y2=part[1]['x'][x_variable],part[1]['y']
            if x1==x2: continue
            m=(y2-y1)/(x2-x1); b=y1-m*x1
            if all(o['y']==m*o['x'][x_variable]+b for o in part):
                seg[(i,j)]={'start':i,'end':j,'count':len(part),'slope':m,'intercept':b,'redundancy':len(part)-2,'ids':[o['id'] for o in part]}
    # DP minimizes segment count; ties prefer greater total within-segment redundancy.
    dp=[None]*(n+1); dp[n]=(0,0,[])
    for i in range(n-1,-1,-1):
        options=[]
        for j in range(i+min_points,n+1):
            item=seg.get((i,j))
            if item and dp[j] is not None:
                tail=dp[j]; options.append((1+tail[0],item['redundancy']+tail[1],[item]+tail[2]))
        if options: dp[i]=min(options,key=lambda z:(z[0],-z[1]))
    if dp[0] is None: return {'status':'no_piecewise_affine_partition','segments':[],'observation_count':n}
    chosen=dp[0][2]; out=[]; thresholds=[]
    for k,item in enumerate(chosen):
        left=rows[item['start']]['x'][x_variable]
        right=rows[item['end']-1]['x'][x_variable]
        boundary=None if k==0 else (chosen[k-1]['_right']+left)/2
        item['_right']=right
        if boundary is not None: thresholds.append(boundary)
        out.append({'segment':k+1,'x_min':str(left),'x_max':str(right),'lower_boundary_exclusive':str(boundary) if boundary is not None else None,'slope':str(item['slope']),'intercept':str(item['intercept']),'observation_ids':item['ids'],'point_count':item['count'],'redundancy':item['redundancy'],'identifiability':'two_point_only_no_internal_redundancy' if item['redundancy']==0 else 'overdetermined_within_segment'})
    holdout=[]
    for o in hold:
        x=o['x'][x_variable]; idx=sum(x>t for t in thresholds); seg=chosen[idx]
        pred=seg['slope']*x+seg['intercept']
        holdout.append({'id':o['id'],'predicted':str(pred),'observed':str(o['y']),'match':pred==o['y'],'extrapolation':x<rows[0]['x'][x_variable] or x>rows[-1]['x'][x_variable]})
    return {'status':'piecewise_affine_partition_found' if all(h['match'] for h in holdout) else 'piecewise_fit_found_holdout_failed','segment_count':len(out),'segments':out,'holdout':holdout,'holdout_pass':all(h['match'] for h in holdout),'objective':'minimum segment count; tie-break maximum total residual degrees of freedom','method':'exact_rational_dynamic_programming','training_observation_count':len(obs),'holdout_observation_count':len(hold),'limitations':['Single independent variable only.','Segmentation is fitted on training observations only; holdout is not used to choose breakpoints.','Every segment is exactly affine and requires at least min_points observations.','Minimum-segment preference can under-segment genuine structure.','Two-point segments determine a line but provide no within-segment redundancy.','No noise, tolerance fitting, or causal interpretation.']}


def _rank(matrix, nvars):
    if not matrix: return 0
    _, piv = rref([row + [Fraction(0)] for row in matrix], nvars)
    return sum(c < nvars for c in piv)

def _least_squares(matrix, target, nvars):
    """Exact-rational normal-equation least squares; returns coefficients and design rank."""
    rank = _rank(matrix, nvars)
    gram = [[sum(row[i]*row[j] for row in matrix) for j in range(nvars)] for i in range(nvars)]
    rhs = [sum(row[i]*y for row, y in zip(matrix, target)) for i in range(nvars)]
    rr, piv = rref([gram[i] + [rhs[i]] for i in range(nvars)], nvars)
    if len(piv) < nvars:
        return None, rank
    coeff = [Fraction(0)] * nvars
    for ri, col in enumerate(piv):
        if col < nvars: coeff[col] = rr[ri][-1]
    return coeff, rank

def discover_noisy(data: dict[str,Any], tolerance, max_features=3, max_candidates=3000, max_depth=2):
    """Bounded symbolic feature discovery with exact-rational least squares and explicit tolerance."""
    tol=q(tolerance)
    if tol < 0: raise DiscoveryError('tolerance must be non-negative')
    vs, all_obs, train, hold = _dataset(data)
    if type(max_features)!=int or not 1<=max_features<=5: raise DiscoveryError('max_features must be 1..5')
    if type(max_candidates)!=int or not 1<=max_candidates<=20000: raise DiscoveryError('max_candidates must be 1..20000')
    if type(max_depth)!=int or not 1<=max_depth<=2: raise DiscoveryError('max_depth must be 1 or 2')
    feats=generate_features(vs,max_depth); columns=[]; names=[]; costs=[]; signatures=set()
    for name,(fn,cost) in feats.items():
        try: col=tuple(fn(o['x']) for o in train)
        except (ZeroDivisionError, OverflowError): continue
        if col in signatures: continue
        signatures.add(col); columns.append(col); names.append(name); costs.append(cost)
    accepted=[]; under=[]; tested=0
    candidate_space_size = sum(math.comb(len(columns), k) for k in range(0, min(max_features, len(columns)) + 1))
    candidate_limit_reached = False
    for k in range(0,min(max_features,len(columns))+1):
        for ix in itertools.combinations(range(len(columns)),k):
            if tested >= max_candidates:
                candidate_limit_reached = True
                break
            tested += 1
            fs=[columns[j] for j in ix]+[tuple(Fraction(1) for _ in train)]
            fnames=[names[j] for j in ix]+['1']; n=len(fs)
            mat=[[fs[j][i] for j in range(n)] for i in range(len(train))]
            target=[o['y'] for o in train]
            coeff, rank=_least_squares(mat,target,n)
            if coeff is None:
                under.append({'features':fnames,'rank':rank,'parameter_count':n,'free_parameters':n-rank})
                continue
            residuals=[sum(coeff[j]*mat[i][j] for j in range(n))-target[i] for i in range(len(train))]
            max_res=max((abs(x) for x in residuals),default=Fraction(0))
            if max_res>tol: continue
            hold_rows=[]; hold_ok=True
            for o in hold:
                try: pred=sum(coeff[j]*(feats[fnames[j]][0](o['x']) if fnames[j]!='1' else 1) for j in range(n))
                except (ZeroDivisionError, KeyError): pred=None
                err=abs(pred-o['y']) if pred is not None else None
                ok=err is not None and err<=tol; hold_ok=hold_ok and ok
                hold_rows.append({'id':o['id'],'predicted':str(pred) if pred is not None else None,'observed':str(o['y']),'absolute_error':str(err) if err is not None else None,'within_tolerance':ok})
            dof=len(train)-rank
            accepted.append({'features':fnames,'coefficients':{fnames[j]:str(coeff[j]) for j in range(n)},'status':'tolerance_fit_with_redundancy' if dof>0 else 'degenerate_tolerance_fit','rank':rank,'parameter_count':n,'free_parameters':0,'training_count':len(train),'residual_degrees_of_freedom':dof,'max_absolute_residual':str(max_res),'sum_squared_residual':str(sum(x*x for x in residuals)),'tolerance':str(tol),'holdout':hold_rows,'holdout_pass':hold_ok,'complexity':sum(costs[j] for j in ix)+k+1})
        if candidate_limit_reached: break
    reliable=[m for m in accepted if m['status']=='tolerance_fit_with_redundancy' and m['holdout_pass'] and len(m['features'])>1]
    reliable.sort(key=lambda m:(m['complexity'],Fraction(m['sum_squared_residual']),m['parameter_count'],tuple(m['features'])))
    manifest_truncated = len(reliable) > 50
    search_complete = not candidate_limit_reached
    if reliable: status = 'noisy_discovery_found' if search_complete else 'noisy_discovery_found_in_incomplete_search'
    elif any(not m['holdout_pass'] for m in accepted): status = 'fits_failed_holdout' if search_complete else 'fits_failed_holdout_in_incomplete_search'
    elif accepted: status = 'tolerance_fit_without_independent_support' if search_complete else 'tolerance_fit_without_independent_support_in_incomplete_search'
    else: status = 'no_candidate_within_tolerance' if search_complete else 'no_candidate_within_tolerance_in_incomplete_search'
    return {'status':status,'variables':vs,'candidate_count':tested,'candidate_space_size':candidate_space_size,
            'candidate_limit_reached':candidate_limit_reached,'search_complete':search_complete,
            'candidate_manifest_limit':50,'candidate_manifest_truncated':manifest_truncated,
            'candidate_manifest_complete':search_complete and not manifest_truncated,
            'reliable_candidate_count':len(reliable),'returned_candidate_count':min(len(reliable),50),
            'results':reliable[:50],'diagnostics':accepted[:50],'non_identifiable':under[:50],
            'tolerance':str(tol),'tolerance_semantics':'absolute error in the target variable units; same tolerance applied to training and holdout',
            'method':'exact_rational_normal_equations_least_squares',
            'provenance':{'training_ids':[o['id'] for o in train],'holdout_ids':[o['id'] for o in hold],'sources':sorted({o['source'] for o in all_obs})},
            'limitations':['Bounded generated feature grammar; not open-ended symbolic regression.','Normal equations can be ill-conditioned in floating-point implementations; this implementation is exact rational but may grow very large.','A single absolute tolerance is not a heteroscedastic noise model.','No automatic outlier rejection, confidence intervals, causal inference, or universal-law proof.','Holdout success is finite-sample evidence only.']}

def discover_robust(data: dict[str,Any], tolerance, max_outliers=1, max_subsets=100, max_features=3, max_candidates=3000, max_depth=2):
    """Diagnose bounded outlier hypotheses without silently deleting observations.

    Excluded points are selected on training data only; holdout observations are
    never used for selection. A hypothesis is retained only when the fitted
    model explains all retained training points within tolerance, has residual
    degrees of freedom, predicts each excluded point outside tolerance, and
    passes every untouched holdout observation.
    """
    tol=q(tolerance)
    if tol < 0: raise DiscoveryError('tolerance must be non-negative')
    if type(max_outliers)!=int or not 1<=max_outliers<=2: raise DiscoveryError('max_outliers must be 1 or 2')
    if type(max_subsets)!=int or not 1<=max_subsets<=500: raise DiscoveryError('max_subsets must be 1..500')
    vs, all_obs, train, hold = _dataset(data)
    # Require enough retained observations to identify a model with at least
    # one residual degree of freedom; this is a conservative global floor.
    if len(train) < 4: raise DiscoveryError('robust diagnosis requires at least four training observations')
    base=discover_noisy(data,tol,max_features,max_candidates,max_depth)
    candidates=[]; tested=0; subset_limit_reached=False
    unscorable_hypothesis_count=0
    unscorable_hypotheses=[]
    unscorable_hypothesis_manifest_limit=100
    subset_space_size = sum(math.comb(len(train), n_remove)
                            for n_remove in range(1, min(max_outliers, len(train)-3) + 1))
    candidate_limit_reached = bool(base.get("candidate_limit_reached", False))
    candidate_manifest_truncated = bool(base.get("candidate_manifest_truncated", False))
    for n_remove in range(1,min(max_outliers,len(train)-3)+1):
        for removed in itertools.combinations(train,n_remove):
            if tested >= max_subsets:
                subset_limit_reached=True; break
            tested+=1
            removed_ids={o['id'] for o in removed}
            subset={**data,'observations':[o for o in data['observations'] if o.get('id') not in removed_ids]}
            # Keep holdout ids untouched. discover_noisy re-parses the subset.
            fit=discover_noisy(subset,tol,max_features,max_candidates,max_depth)
            candidate_limit_reached = candidate_limit_reached or fit.get("candidate_limit_reached", False)
            candidate_manifest_truncated = candidate_manifest_truncated or fit.get("candidate_manifest_truncated", False)
            for model in fit.get('results',[]):
                # Reconstruct the discovered feature expression on original data.
                names=model['features']; coeff=[q(model['coefficients'][name]) for name in names]
                feats=generate_features(vs,max_depth)
                def predict(o):
                    total=Fraction(0)
                    for name,c in zip(names,coeff):
                        total += c*(Fraction(1) if name=='1' else feats[name][0](o['x']))
                    return total
                excluded=[]; all_flagged=True
                try:
                    for o in removed:
                        pred=predict(o); err=abs(pred-o['y'])
                        excluded.append({'id':o['id'],'predicted':str(pred),'observed':str(o['y']),'absolute_error':str(err),'outside_tolerance':err>tol})
                        all_flagged=all_flagged and err>tol
                except ZeroDivisionError as exc:
                    unscorable_hypothesis_count += 1
                    if len(unscorable_hypotheses) < unscorable_hypothesis_manifest_limit:
                        unscorable_hypotheses.append({
                            'removed_observation_ids': sorted(removed_ids),
                            'features': list(names),
                            'reason_code': 'UNDEFINED_FEATURE_VALUE',
                            'exception_type': type(exc).__name__,
                        })
                    continue
                except KeyError as exc:
                    unscorable_hypothesis_count += 1
                    if len(unscorable_hypotheses) < unscorable_hypothesis_manifest_limit:
                        unscorable_hypotheses.append({
                            'removed_observation_ids': sorted(removed_ids),
                            'features': list(names),
                            'reason_code': 'MISSING_FEATURE_OR_STATE_KEY',
                            'missing_key': str(exc.args[0]) if exc.args else None,
                            'exception_type': type(exc).__name__,
                        })
                    continue
                if not all_flagged or model['status']!='tolerance_fit_with_redundancy' or not model['holdout_pass']:
                    continue
                candidates.append({'excluded_observations':excluded,'model':model,'retained_training_ids':[o['id'] for o in train if o['id'] not in removed_ids],'selection_basis':'training residual only; excluded points must remain outside tolerance','holdout_ids':[o['id'] for o in hold]})
        if subset_limit_reached: break
    # Deduplicate identical model/exclusion explanations; retain competing hypotheses.
    seen=set(); unique=[]
    for c in candidates:
        key=(tuple(x['id'] for x in c['excluded_observations']),tuple(c['model']['features']),tuple(sorted(c['model']['coefficients'].items())))
        if key not in seen: seen.add(key); unique.append(c)
    unique.sort(key=lambda c:(len(c['excluded_observations']),c['model']['complexity'],Fraction(c['model']['sum_squared_residual']),tuple(x['id'] for x in c['excluded_observations'])))
    hypothesis_manifest_truncated = len(unique) > 50
    unscorable_hypothesis_manifest_truncated = unscorable_hypothesis_count > len(unscorable_hypotheses)
    # A hypothesis that cannot be scored is unresolved evidence, not a negative
    # result. Keep the overall search explicitly incomplete.
    search_complete = (not subset_limit_reached and not candidate_limit_reached
                       and not candidate_manifest_truncated and not hypothesis_manifest_truncated
                       and unscorable_hypothesis_count == 0)
    status = ('outlier_hypotheses_found' if search_complete else 'outlier_hypotheses_found_in_incomplete_search') if unique else ('no_supported_outlier_hypothesis' if search_complete else 'no_supported_outlier_hypothesis_in_incomplete_search')
    return {'status':status,'search_complete':search_complete,'subset_space_size':subset_space_size,
            'subset_count':tested,'subset_limit_reached':subset_limit_reached,
            'candidate_limit_reached':candidate_limit_reached,'candidate_manifest_truncated':candidate_manifest_truncated,
            'hypothesis_manifest_truncated':hypothesis_manifest_truncated,'hypothesis_count':len(unique),
            'unscorable_hypothesis_count':unscorable_hypothesis_count,
            'unscorable_hypotheses':unscorable_hypotheses,
            'unscorable_hypothesis_manifest_limit':unscorable_hypothesis_manifest_limit,
            'unscorable_hypothesis_manifest_truncated':unscorable_hypothesis_manifest_truncated,
            'baseline_status':base['status'],'baseline_models':base.get('results',[])[:20],
            'hypotheses':unique[:50],'max_outliers':max_outliers,'tolerance':str(tol),
            'holdout_ids':[o['id'] for o in hold],
            'provenance':{'training_ids':[o['id'] for o in train],'sources':sorted({o['source'] for o in all_obs})},
            'interpretation':'These are competing data-quality hypotheses, not confirmed bad measurements. No observation is deleted from the source dataset.',
            'limitations':['Only one- or two-point exclusion hypotheses are enumerated.','Outlier selection is performed on training data; untouched holdout is used only for model checking.','A point outside tolerance is not proof of measurement error; an omitted mechanism or regime change may explain it.','No automatic data deletion, robust probability model, heteroscedastic noise model, or causal diagnosis.','Search is bounded by the generated feature grammar and subset/candidate limits.']}


def _clip_constraints_for_affine(obs, x_variable, tolerance):
    """Return half-planes A*a + B*b <= C for y=a*x+b within tolerance."""
    cons=[]
    for o in obs:
        x=o['x'][x_variable]; y=o['y']
        cons.append((x, Fraction(1), y+tolerance, o['id'], 'upper'))
        cons.append((-x, Fraction(-1), -y+tolerance, o['id'], 'lower'))
    return cons

def _affine_feasible_vertices(constraints):
    """Enumerate exact intersections of boundary pairs and retain feasible vertices."""
    vertices=set()
    for i,(a1,b1,c1,*_) in enumerate(constraints):
        for a2,b2,c2,*_ in constraints[i+1:]:
            det=a1*b2-a2*b1
            if det==0: continue
            a=(c1*b2-c2*b1)/det
            b=(a1*c2-a2*c1)/det
            if all(u*a+v*b<=w for u,v,w,*_ in constraints):
                vertices.add((a,b))
    return sorted(vertices)

def discover_affine_intervals(data: dict[str,Any], x_variable: str, tolerance):
    """Exact feasible parameter polygon for y=a*x+b under absolute-error bounds.

    This is a bounded two-parameter linear-inequality solver, not a general
    interval arithmetic or arbitrary-dimensional polyhedral engine.
    """
    tol=q(tolerance)
    if tol<0: raise DiscoveryError('tolerance must be non-negative')
    vs,all_obs,train,hold=_dataset(data)
    if len(vs)!=1 or x_variable not in vs:
        raise DiscoveryError('affine interval mode requires exactly one declared variable')
    if len({o['x'][x_variable] for o in train})<2:
        return {'status':'unbounded_or_unidentifiable','variable':x_variable,'tolerance':str(tol),'parameter_ranges':{'slope':None,'intercept':None},'reason':'training observations do not contain at least two distinct x values','training_ids':[o['id'] for o in train],'holdout_ids':[o['id'] for o in hold]}
    constraints=_clip_constraints_for_affine(train,x_variable,tol)
    vertices=_affine_feasible_vertices(constraints)
    if not vertices:
        return {'status':'no_feasible_parameter_set','variable':x_variable,'tolerance':str(tol),'parameter_ranges':None,'training_ids':[o['id'] for o in train],'holdout_ids':[o['id'] for o in hold],'method':'exact_rational_half_plane_intersection'}
    slopes=[v[0] for v in vertices]; intercepts=[v[1] for v in vertices]
    # With at least two distinct x values, these paired strip constraints bound
    # both dimensions; enumerate all vertices to obtain exact extrema.
    slope_range=(min(slopes),max(slopes)); intercept_range=(min(intercepts),max(intercepts))
    holdout=[]
    for o in hold:
        x=o['x'][x_variable]
        predictions=[a*x+b for a,b in vertices]
        lo,hi=min(predictions),max(predictions)
        target_lo,target_hi=o['y']-tol,o['y']+tol
        holdout.append({'id':o['id'],'predicted_range':[str(lo),str(hi)],'acceptable_observation_range':[str(target_lo),str(target_hi)],'range_intersects':max(lo,target_lo)<=min(hi,target_hi),'note':'Per-observation compatibility only; intersections are not proof that one shared parameter pair satisfies every holdout point.'})
    unique=len(vertices)==1
    return {'status':'unique_parameter_pair' if unique else 'feasible_parameter_region','variable':x_variable,'model':'y = a*x + b','tolerance':str(tol),'tolerance_semantics':'absolute error in target variable units','parameter_ranges':{'slope':[str(slope_range[0]),str(slope_range[1])],'intercept':[str(intercept_range[0]),str(intercept_range[1])]},'feasible_vertex_count':len(vertices),'feasible_vertices':[{'slope':str(a),'intercept':str(b)} for a,b in vertices[:200]],'vertices_truncated':len(vertices)>200,'training_count':len(train),'training_ids':[o['id'] for o in train],'holdout_count':len(hold),'holdout':holdout,'holdout_all_individually_compatible':all(x['range_intersects'] for x in holdout),'method':'exact_rational_half_plane_intersection','provenance':{'sources':sorted({o['source'] for o in all_obs})},'limitations':['Single-variable affine model y=a*x+b only.','Exact rational half-plane vertex enumeration; complexity grows quadratically with constraint count.','Parameter ranges are projections of the joint feasible polygon; arbitrary combinations inside the rectangular ranges may not themselves be feasible.','Holdout compatibility is reported per point and does not establish one common parameter pair across all holdout observations.','Tolerance is a fixed absolute error in target units, not a probabilistic noise model.','No causal interpretation or universal-law proof.']}

def main():
    p=argparse.ArgumentParser(description='ADGI bounded exact-rational symbolic discovery')
    p.add_argument('dataset'); p.add_argument('--max-features',type=int,default=3); p.add_argument('--max-candidates',type=int,default=3000); p.add_argument('--max-depth',type=int,default=2); p.add_argument('--piecewise',action='store_true'); p.add_argument('--tolerance',help='absolute target-unit tolerance; enables rational least-squares discovery'); p.add_argument('--affine-intervals',action='store_true',help='compute exact feasible slope/intercept ranges for single-variable affine models; requires --tolerance'); p.add_argument('--robust',action='store_true',help='diagnose bounded outlier hypotheses; requires --tolerance'); p.add_argument('--max-outliers',type=int,default=1); p.add_argument('--max-subsets',type=int,default=100); p.add_argument('--x-variable'); p.add_argument('--min-segment-points',type=int,default=2); p.add_argument('--output')
    a=p.parse_args(); data=json.loads(Path(a.dataset).read_text(encoding='utf-8')); out=discover_affine_intervals(data,a.x_variable or data.get('variables',[None])[0],a.tolerance) if a.affine_intervals and a.tolerance is not None else (discover_piecewise(data,a.x_variable or data.get('variables',[None])[0],a.min_segment_points) if a.piecewise else (discover_robust(data,a.tolerance,a.max_outliers,a.max_subsets,a.max_features,a.max_candidates,a.max_depth) if a.robust and a.tolerance is not None else (discover_noisy(data,a.tolerance,a.max_features,a.max_candidates,a.max_depth) if a.tolerance is not None else discover(data,a.max_features,a.max_candidates,a.max_depth))))
    if a.affine_intervals and a.tolerance is None: p.error('--affine-intervals requires --tolerance')
    if a.robust and a.tolerance is None: p.error('--robust requires --tolerance')
    s=json.dumps(out,indent=2,ensure_ascii=False)
    if a.output: Path(a.output).write_text(s,encoding='utf-8')
    print(json.dumps({k:out[k] for k in tuple(k for k in ('status','generated_feature_count','candidate_count','candidate_limit_reached','segment_count') if k in out)},indent=2))
if __name__=='__main__': main()


def discover_with_sealed_protocol(data: dict[str, Any], train_ids: list[str],
                                  validation_ids: list[str], sealed_test_ids: list[str],
                                  freeze_path: str | Path, unseal_path: str | Path,
                                  code_commit: str, max_features: int = 3,
                                  max_candidates: int = 3000, max_depth: int = 2) -> dict[str, Any]:
    """Run TRAIN generation, VALIDATION selection, then one-time SEALED_TEST evaluation.

    SEALED_TEST rows are excluded from the dataset passed to the candidate
    generator. Their content digest is bound into the freeze manifest.
    """
    if not isinstance(data, dict) or not isinstance(data.get("observations"), list):
        raise DiscoveryError("data.observations must be a list")
    observations = data["observations"]
    by_id = {}
    for index, row in enumerate(observations):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise DiscoveryError(f"observations[{index}] requires a non-empty id")
        if row["id"] in by_id:
            raise DiscoveryError(f"duplicate observation id: {row['id']}")
        by_id[row["id"]] = row
    partitions = (train_ids, validation_ids, sealed_test_ids)
    if any(not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not x for x in ids)
           for ids in partitions):
        raise DiscoveryError("TRAIN, VALIDATION, and SEALED_TEST ID lists must be non-empty strings")
    all_ids = set().union(*(set(ids) for ids in partitions))
    if all_ids != set(by_id):
        missing = sorted(set(by_id) - all_ids)
        unknown = sorted(all_ids - set(by_id))
        raise DiscoveryError(f"split IDs must cover observations exactly; unassigned={missing}, unknown={unknown}")
    train = [by_id[x] for x in train_ids]
    validation = [by_id[x] for x in validation_ids]
    sealed = [by_id[x] for x in sealed_test_ids]
    # Validate schema, rational values, and source metadata for every split,
    # including SEALED_TEST, without passing sealed rows to candidate search.
    _dataset({"variables": data.get("variables"), "observations": observations,
              "holdout_ids": list(validation_ids) + list(sealed_test_ids)})
    split_manifest = build_split_manifest(train, validation, sealed)
    candidate_data = {
        "variables": list(data.get("variables", [])),
        "observations": train + validation,
        "holdout_ids": list(validation_ids),
    }
    validation_result = discover(candidate_data, max_features=max_features,
                                 max_candidates=max_candidates, max_depth=max_depth)
    candidate_manifest = []
    for model in validation_result.get("results", []):
        canonical = json.dumps(model, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        candidate_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        candidate_manifest.append({"candidate_id": candidate_id, "model": model})
    configuration = {
        "algorithm": "discover_with_sealed_protocol.v1",
        "max_features": max_features,
        "max_candidates": max_candidates,
        "max_depth": max_depth,
        "train_ids": list(train_ids),
        "validation_ids": list(validation_ids),
        "sealed_test_ids": list(sealed_test_ids),
    }
    reported_train_ids = set(validation_result.get("provenance", {}).get("training_ids", []))
    reported_validation_ids = set(validation_result.get("provenance", {}).get("holdout_ids", []))
    if reported_train_ids != set(train_ids) or reported_validation_ids != set(validation_ids):
        raise DiscoveryError("candidate-selection provenance does not match the declared TRAIN/VALIDATION split")
    selection_ids = list(train_ids) + list(validation_ids)
    freeze = freeze_experiment(
        split_manifest, candidate_manifest, configuration, code_commit, freeze_path,
        selection_observation_ids=selection_ids,
    )
    candidate_manifest_complete = (
        validation_result.get("search_complete") is True
        and validation_result.get("candidate_manifest_complete") is True
        and not validation_result.get("candidate_limit_reached", False)
        and not validation_result.get("candidate_manifest_truncated", False)
    )
    if candidate_manifest and not candidate_manifest_complete:
        return {
            "status": "sealed_test_blocked_incomplete_candidate_manifest",
            "candidate_generation": validation_result,
            "candidate_manifest": candidate_manifest,
            "candidate_manifest_sha256": freeze["candidate_manifest_sha256"],
            "candidate_manifest_complete": False,
            "candidate_manifest_truncated": True,
            "freeze_record": freeze,
            "unseal_record": None,
            "sealed_test_evaluation": {
                "status": "NOT_OPENED_INCOMPLETE_CANDIDATE_MANIFEST",
                "role": "SEALED_TEST",
                "used_for_candidate_generation": False,
                "used_for_candidate_selection": False,
            },
            "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
            "claim_scope": "SEALED_TEST remains unopened because candidate enumeration or the frozen candidate manifest is incomplete. Increase the declared search/manifest budget and create a new freeze before any sealed evaluation.",
        }
    if not candidate_manifest:
        return {
            "status": "no_candidate_to_evaluate" if validation_result.get("search_complete", False) else "search_incomplete_no_candidate",
            "candidate_generation": validation_result,
            "candidate_manifest": [],
            "candidate_manifest_sha256": freeze["candidate_manifest_sha256"],
            "candidate_manifest_complete": candidate_manifest_complete,
            "candidate_manifest_truncated": not candidate_manifest_complete,
            "freeze_record": freeze,
            "unseal_record": None,
            "sealed_test_evaluation": {
                "status": "NOT_OPENED_NO_CANDIDATES",
                "role": "SEALED_TEST",
                "used_for_candidate_generation": False,
                "used_for_candidate_selection": False,
            },
            "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
        }
    released, unseal_record = unseal_sealed_test(
        freeze_path, train, validation, sealed, unseal_path,
        candidate_manifest=candidate_manifest, configuration=configuration,
        code_commit=code_commit,
    )
    feature_map = generate_features(list(data["variables"]), max_depth)
    sealed_results = []
    for item in candidate_manifest:
        model = item["model"]
        names = model["features"]
        coefficients = [q(model["coefficients"][name]) for name in names]
        predictions = []
        for observation in released:
            state = {name: q(value) for name, value in observation["state"].items()}
            try:
                predicted = sum(
                    coefficients[index] * (
                        Fraction(1) if name == "1" else feature_map[name][0](state)
                    )
                    for index, name in enumerate(names)
                )
            except (ZeroDivisionError, KeyError):
                predicted = None
            observed = q(observation["value"])
            predictions.append({
                "observation_id": observation["id"],
                "predicted": str(predicted) if predicted is not None else None,
                "observed": str(observed),
                "match": predicted == observed,
            })
        sealed_results.append({
            "candidate_id": item["candidate_id"],
            "predictions": predictions,
            "sealed_test_pass": all(row["match"] for row in predictions),
        })
    pass_count = sum(item["sealed_test_pass"] for item in sealed_results)
    if pass_count:
        final_status = "sealed_test_passed" if candidate_manifest_complete else "sealed_test_passed_incomplete_candidate_manifest"
    else:
        final_status = "sealed_test_failed" if candidate_manifest_complete else "sealed_test_no_pass_incomplete_candidate_manifest"
    return {
        "status": final_status,
        "candidate_generation": validation_result,
        "candidate_manifest": candidate_manifest,
        "candidate_manifest_sha256": freeze["candidate_manifest_sha256"],
        "candidate_manifest_complete": candidate_manifest_complete,
        "candidate_manifest_truncated": not candidate_manifest_complete,
        "sealed_test_pass_count": pass_count,
        "sealed_test_candidate_count": len(candidate_manifest),
        "uniqueness_established": False,
        "freeze_record": freeze,
        "unseal_record": unseal_record,
        "sealed_test_evaluation": {
            "status": "EVALUATED_NOT_USED_FOR_SELECTION",
            "role": "SEALED_TEST",
            "used_for_candidate_generation": False,
            "used_for_candidate_selection": False,
            "candidate_order_preserved": True,
            "candidate_results": sealed_results,
        },
        "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
        "claim_scope": "SEALED_TEST was evaluated only after candidate manifest, configuration, and code commit were frozen. This local protocol does not provide independent custody or cryptographic blinding.",
    }
