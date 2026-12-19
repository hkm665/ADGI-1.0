import json
from pathlib import Path
from pcse_joint_belief import Model
from pcse_execution_attribution import ExecutionAwareFilter, UnknownResponseProposer

def main():
    a=Model("A",{("s0","probe"):{"s1":1.0},("s0","idle"):{"s0":1.0},
                 ("s1","probe"):{"s1":1.0},("s1","idle"):{"s1":1.0}},
            {"s0":{"start":1.0},"s1":{"red":1.0}})
    b=Model("B",{("s0","probe"):{"s1":1.0},("s0","idle"):{"s0":1.0},
                 ("s1","probe"):{"s1":1.0},("s1","idle"):{"s1":1.0}},
            {"s0":{"start":1.0},"s1":{"blue":1.0}})
    modes={"normal":{"probe":"probe"},"failed_noop":{"probe":"idle"}}
    priors={"normal":0.9,"failed_noop":0.1}
    reports={"normal":{"executed":0.99,"not_executed":0.01},
             "failed_noop":{"executed":0.01,"not_executed":0.99}}
    def fresh():
        return ExecutionAwareFilter([a,b],["s0","s1"],modes,priors,reports,
                                    prior={(m,"s0",e):priors[e] for m in ("A","B") for e in modes})
    failure=fresh().update("probe","start","not_executed")
    normal=fresh().update("probe","red","executed")
    unexplained=fresh().update("probe","green","executed")
    proposer=UnknownResponseProposer()
    for i,(s,act,obs) in enumerate([("s0","a","amber"),("s0","a","amber"),
                                     ("s1","b","violet"),("s1","b","violet")]):
        proposer.add(trial_id=str(i),state=s,action=act,observation=obs,
                     execution_status="executed",feedback_confirmed=True)
    proposal=proposer.propose()
    result={"benchmark":"pcse_execution_attribution_v1",
            "execution_failure_case":failure,"normal_execution_case":normal,
            "normal_execution_unexplained_observation":unexplained,
            "unknown_response_proposal":proposal,
            "limitations":["finite known candidate mechanisms for attribution","single-step discrete execution modes",
                           "telemetry likelihoods supplied not learned","unknown response signature is a proposal, not an activated transition model",
                           "synthetic deterministic observations only"]}
    Path("pcse_execution_attribution_benchmark.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2,sort_keys=True))
    assert failure["diagnosis"]=="execution_fault_likely"
    assert normal["diagnosis"]=="execution_consistent"
    assert unexplained["diagnosis"]=="normal_execution_but_observation_unexplained"
    assert not unexplained["belief_updated"]
    assert proposal["status"]=="candidate_proposed_not_activated"
    print("PCSE_EXECUTION_ATTRIBUTION_BENCHMARK=PASS")
if __name__=="__main__": main()
