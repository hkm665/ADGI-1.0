"""Induce parameterized action schemas from language spans and observed state pairs.

This is a bounded, data-driven operator learner. It reuses a separately learned
span model to bind actor/action/object, then induces precondition/effect templates
from before/after observations. Preconditions are observational candidates, not
causal facts, unless the data collection protocol independently establishes that.
No action verb inventory or hand-authored operator schema is used.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from typing import Any
import hashlib, json

class ActionInductionError(ValueError):
    pass


def _facts(state: Any, label: str) -> set[tuple[str, str, str | None]]:
    if not isinstance(state, dict) or not isinstance(state.get("facts"), list):
        raise ActionInductionError(f"{label} must contain a facts list")
    out=set()
    for i, f in enumerate(state["facts"]):
        if not isinstance(f, dict) or not isinstance(f.get("predicate"), str) or not f["predicate"].strip():
            raise ActionInductionError(f"{label}.facts[{i}] requires predicate")
        subject=f.get("subject", "")
        obj=f.get("object")
        if not isinstance(subject,str) or (obj is not None and not isinstance(obj,str)):
            raise ActionInductionError(f"{label}.facts[{i}] subject/object must be strings")
        out.add((f["predicate"],subject,obj))
    return out


def _extract_roles(utterance: str, language_model: dict[str,Any]) -> dict[str,str] | None:
    from .induced_language_grounding import interpret_with_induced_model
    parsed=interpret_with_induced_model(utterance,language_model)
    if parsed.get("status") != "conditional": return None
    spans=parsed.get("spans",[])
    # This first action learner deliberately accepts one positive, simple clause.
    if any(s["label"] in {"NEG","CONJ"} for s in spans): return None
    by={k:[s["text"] for s in spans if s["label"]==k] for k in ("ACTOR","ACTION","OBJECT")}
    if any(len(by[k]) != 1 for k in by): return None
    return {"actor":by["ACTOR"][0],"action":by["ACTION"][0],"object":by["OBJECT"][0]}


def _template(fact: tuple[str,str,str|None], roles: dict[str,str]) -> tuple[str,str,str|None]:
    pred,subj,obj=fact
    def bind(v):
        if v == roles["actor"]: return "$actor"
        if v == roles["object"]: return "$object"
        return v
    return pred,bind(subj),bind(obj) if obj is not None else None


def _render(template: tuple[str,str,str|None], roles: dict[str,str]) -> dict[str,Any]:
    p,s,o=template
    def unbind(v): return roles["actor"] if v=="$actor" else roles["object"] if v=="$object" else v
    result={"predicate":p,"subject":unbind(s)}
    if o is not None: result["object"]=unbind(o)
    return result


def _validate_rows(rows: Any, label: str, language_model: dict[str,Any]) -> list[dict[str,Any]]:
    if not isinstance(rows,list) or not rows: raise ActionInductionError(f"{label} must be a non-empty list")
    out=[]; ids=set()
    for i,row in enumerate(rows):
        if not isinstance(row,dict) or not isinstance(row.get("id"),str) or not row["id"]: raise ActionInductionError(f"{label}[{i}] requires id")
        if row["id"] in ids: raise ActionInductionError(f"duplicate {label} id: {row['id']}")
        ids.add(row["id"])
        utterance=row.get("utterance")
        if not isinstance(utterance,str) or not utterance: raise ActionInductionError(f"{label}[{i}] requires utterance")
        outcome=row.get("outcome")
        if outcome not in {"success","blocked"}: raise ActionInductionError(f"{label}[{i}] outcome must be success or blocked")
        before=_facts(row.get("before"),f"{label}[{i}].before")
        after=_facts(row.get("after"),f"{label}[{i}].after")
        roles=_extract_roles(utterance,language_model)
        if roles is None: raise ActionInductionError(f"{label}[{i}] utterance has no unambiguous learned ACTOR/ACTION/OBJECT spans: {utterance}")
        if outcome=="blocked" and before!=after: raise ActionInductionError(f"{label}[{i}] blocked trial must not change state")
        if outcome=="success" and before==after: raise ActionInductionError(f"{label}[{i}] successful trial must show an observed state change")
        out.append({"id":row["id"],"utterance":utterance,"outcome":outcome,"before":before,"after":after,"roles":roles})
    return out


def _schema_for(action: str, rows: list[dict[str,Any]]) -> dict[str,Any]:
    successes=[r for r in rows if r["outcome"]=="success"]
    blocked=[r for r in rows if r["outcome"]=="blocked"]
    if len(successes)<2: return {"action":action,"status":"insufficient_support","success_count":len(successes),"blocked_count":len(blocked),"preconditions":[],"add_effects":[],"delete_effects":[]}
    before_sets=[{_template(f,r["roles"]) for f in r["before"]} for r in successes]
    add_sets=[{_template(f,r["roles"]) for f in (r["after"]-r["before"])} for r in successes]
    del_sets=[{_template(f,r["roles"]) for f in (r["before"]-r["after"])} for r in successes]
    common_before=set.intersection(*before_sets) if before_sets else set()
    common_add=set.intersection(*add_sets) if add_sets else set()
    common_del=set.intersection(*del_sets) if del_sets else set()
    candidates=[]
    for candidate in sorted(common_before):
        contrast_signatures=set()
        for row in blocked:
            normalized={_template(f,row["roles"]) for f in row["before"]}
            if candidate not in normalized:
                signature=(row["roles"]["actor"],row["roles"]["object"],tuple(sorted(normalized)))
                contrast_signatures.add(signature)
        absent_in_blocked=len(contrast_signatures)
        if blocked and absent_in_blocked >= 5:
            candidates.append({"fact_template":list(candidate),"positive_support":len(successes),"contrasting_blocked_trials":absent_in_blocked,"status":"observational_candidate"})
    return {
        "action":action,"status":"conditional" if common_add or common_del else "no_stable_effect",
        "parameter_roles":["actor","object"],"success_count":len(successes),"blocked_count":len(blocked),
        "preconditions":candidates,
        "precondition_status":"observational_candidate" if candidates else ("insufficient_contrast" if common_before and blocked else "no_contrast_data"),
        "precondition_minimum_blocked_contrasts":5,
        "add_effects":[list(x) for x in sorted(common_add)],
        "delete_effects":[list(x) for x in sorted(common_del)],
        "evidence":{"effect_intersection_across_successes":True,"precondition_contrast_available":bool(blocked),"causal_identification":False},
        "limitations":["Preconditions are observational contrasts, not proven causal necessities.","Only effects invariant across the supplied successful examples are retained.","Action forms are clustered only when their independently induced parameterized effects match; this is observational equivalence, not proof of synonymy."]
    }


def train_action_models(dataset: dict[str,Any], language_model: dict[str,Any]) -> dict[str,Any]:
    if not isinstance(dataset,dict): raise ActionInductionError("dataset must be an object")
    train=_validate_rows(dataset.get("training"),"training",language_model)
    hold=_validate_rows(dataset.get("holdout"),"holdout",language_model)
    if {r["id"] for r in train}&{r["id"] for r in hold}: raise ActionInductionError("training and holdout IDs must be disjoint")
    groups=defaultdict(list)
    for row in train: groups[row["roles"]["action"]].append(row)
    schemas={action:_schema_for(action,rows) for action,rows in sorted(groups.items())}
    # Cluster surface action forms only when independently induced effect signatures match.
    # This is observational equivalence, not proof of lexical synonymy.
    signature_groups=defaultdict(list)
    for action,schema in schemas.items():
        if schema.get("status")=="conditional":
            signature=(tuple(tuple(x) for x in schema.get("add_effects",[])),tuple(tuple(x) for x in schema.get("delete_effects",[])))
            signature_groups[signature].append(action)
    action_clusters=[]
    for signature,members in signature_groups.items():
        if len(members)>1:
            action_clusters.append({"members":sorted(members),"basis":"matching independently induced parameterized effect signatures","status":"observational_equivalence_only"})
    evaluations=[]
    for row in hold:
        schema=schemas.get(row["roles"]["action"])
        if not schema or schema["status"]!="conditional":
            evaluations.append({"id":row["id"],"status":"unknown","expected":row["outcome"],"delta_exact":False}); continue
        roles=row["roles"]
        before_templates={_template(f,roles) for f in row["before"]}
        applicable=True if not schema["preconditions"] else all(tuple(p["fact_template"]) in before_templates for p in schema["preconditions"])
        if not applicable:
            evaluations.append({"id":row["id"],"status":"not_applicable","expected":row["outcome"],"delta_exact":row["outcome"]=="blocked"})
            continue
        predicted_add={tuple(x) for x in schema["add_effects"]}
        predicted_del={tuple(x) for x in schema["delete_effects"]}
        observed_add={_template(f,roles) for f in row["after"]-row["before"]}
        observed_del={_template(f,roles) for f in row["before"]-row["after"]}
        exact=predicted_add==observed_add and predicted_del==observed_del
        evaluations.append({"id":row["id"],"status":"applicable","expected":row["outcome"],"delta_exact":exact,"predicted_add_count":len(predicted_add),"observed_add_count":len(observed_add)})
    exact=sum(x["delta_exact"] for x in evaluations)
    known_chars=set(language_model.get("training_characters",[]))
    holdout_param_chars=[c for row in hold for c in (row["roles"]["actor"]+row["roles"]["object"])]
    oov_param_chars=[c for c in holdout_param_chars if c not in known_chars]
    model={"schema_version":1,"method":"induce parameterized action schemas from learned language spans and aligned before/after state observations; intersection-based effect induction plus contrastive precondition candidates","data_provenance":dataset.get("provenance","unspecified; must not be treated as real-world evidence"),"training_ids":[r["id"] for r in train],"holdout_ids":[r["id"] for r in hold],"schemas":schemas,"action_clusters":action_clusters,
           "evaluation":{"holdout_count":len(hold),"exact_outcome_or_delta_count":exact,"exact_rate":exact/len(hold),"oov_parameter_character_count":len(oov_param_chars),"parameter_character_count":len(holdout_param_chars),"oov_parameter_character_rate":len(oov_param_chars)/len(holdout_param_chars) if holdout_param_chars else 0.0,"cases":evaluations,"holdout_used_for_learning":False},
           "assurance":"Predictions are conditional hypotheses. This learner does not mutate supplied state and does not establish causal necessity without controlled interventions."}
    model["fingerprint"]=hashlib.sha256(json.dumps(model,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    return model


def predict_action_from_roles(roles: dict[str, str], state: dict[str,Any], action_model: dict[str,Any]) -> dict[str,Any]:
    """Predict from a previously grounded semantic frame; never mutate state."""
    if not isinstance(roles,dict) or any(not isinstance(roles.get(k),str) or not roles[k].strip()
                                         for k in ("actor","action","object")):
        raise ActionInductionError("roles must contain non-empty actor, action, and object strings")
    schema=action_model.get("schemas",{}).get(roles["action"])
    matched_action=roles["action"]
    identity_basis="surface_form_match"
    for cluster in action_model.get("action_clusters",[]):
        if roles["action"] in cluster.get("members",[]):
            identity_basis="observational_effect_equivalence"
            if not schema:
                matched_action=sorted(cluster["members"])[0]
                schema=action_model.get("schemas",{}).get(matched_action)
            break
    if not schema or schema.get("status")!="conditional":
        return {"status":"unknown","roles":roles,"reason":"no supported induced action schema","proposed_delta":[],"state_mutated":False}
    if schema.get("precondition_status") == "insufficient_contrast":
        return {"status":"unknown","roles":roles,"matched_action":matched_action,"reason":"precondition evidence has fewer than five blocked contrasts; applicability is not inferred","proposed_delta":[],"state_mutated":False,"precondition_status":"insufficient_contrast"}
    before=_facts(state,"state")
    missing=[]
    for pre in schema["preconditions"]:
        template=tuple(pre["fact_template"])
        if template not in {_template(f,roles) for f in before}: missing.append(_render(template,roles))
    if missing:
        return {"status":"not_applicable","roles":roles,"missing_preconditions":missing,"proposed_delta":[],"state_mutated":False,"assurance":"Observed contrast only; absence does not prove impossibility."}
    add=[_render(tuple(x),roles) for x in schema["add_effects"]]
    delete=[_render(tuple(x),roles) for x in schema["delete_effects"]]
    return {"status":"conditional_prediction","roles":roles,"matched_action":matched_action,"action_identity_basis":identity_basis,"preconditions_checked":len(schema["preconditions"]),"precondition_status":schema.get("precondition_status","no_contrast_data"),"proposed_delta":{"add":add,"delete":delete},"state_mutated":False,"assurance":"Predicted from induced examples; requires independent observation or verifier before committing."}


def predict_action(utterance: str, state: dict[str,Any], language_model: dict[str,Any], action_model: dict[str,Any]) -> dict[str,Any]:
    if not isinstance(utterance,str) or not utterance: raise ActionInductionError("utterance must be non-empty")
    roles=_extract_roles(utterance,language_model)
    if roles is None:
        return {"status":"unknown","reason":"no unambiguous learned actor/action/object structure","proposed_delta":[],"state_mutated":False}
    return predict_action_from_roles(roles,state,action_model)
