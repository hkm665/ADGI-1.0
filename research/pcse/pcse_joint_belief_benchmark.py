import json
from pathlib import Path
from pcse_joint_belief import Model, JointBeliefFilter

def main():
    a=Model("A",{("s0","probe"):{"s1":1.0},("s0","idle"):{"s0":1.0},
             ("s1","probe"):{"s1":1.0},("s1","idle"):{"s1":1.0}},
            {"s0":{"start":1.0},"s1":{"red":1.0}})
    b=Model("B",{("s0","probe"):{"s1":1.0},("s0","idle"):{"s0":1.0},
             ("s1","probe"):{"s1":1.0},("s1","idle"):{"s1":1.0}},
            {"s0":{"start":1.0},"s1":{"blue":1.0}})
    f=JointBeliefFilter([a,b],["s0","s1"])
    scores={x:f.expected_information_gain(x) for x in ("idle","probe")}
    choice=f.choose_action(["idle","probe"])
    feedback=f.update("probe","red",execution_confirmed=True)
    result={"benchmark":"pcse_joint_hidden_state_v1","scores":scores,
            "chosen_action":choice["action"],"feedback":feedback,
            "limitations":["two known deterministic mechanisms","no execution-fault inference",
                           "no unknown-mechanism generation","not a natural-language evaluation"]}
    Path("pcse_joint_belief_benchmark.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
    assert choice["action"]=="probe"
    assert feedback["mechanism_posterior"]["A"]>.999
    print("PCSE_JOINT_BELIEF_BENCHMARK=PASS")
if __name__=="__main__": main()
