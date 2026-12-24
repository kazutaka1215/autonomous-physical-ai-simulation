"""Evaluation: 10 trials, randomized cube positions, mixed failure injection.

Scenarios cycle: normal, normal, grasp_offset, drop, normal,
grasp_offset, drop, normal, grasp_offset, drop  (6 failure trials)
"""
import json, random, time
import numpy as np
from robot_env import RobotEnv, TARGETS
from planner import GeminiPlanner
from agent import run_agent

INSTRUCTION = "赤・青・緑のキューブを、それぞれ同じ色のゾーンに仕分けてください。"
SCENARIOS = ["normal", "normal", "offset", "drop", "normal",
             "offset", "drop", "normal", "offset", "drop"]
INJECT = {"normal": None,
          "offset": {"grasp_offset_first": (0.045, 0.0)},
          "drop": {"drop_first_carry": True}}


def random_positions(rng):
    while True:
        pos = {name: (round(rng.uniform(0.42, 0.58), 3),
                      round(rng.uniform(-0.18, 0.18), 3))
               for name in TARGETS}
        pts = list(pos.values())
        if any(np.linalg.norm(np.array(pts[i]) - np.array(pts[j])) < 0.11
               for i in range(3) for j in range(i + 1, 3)):
            continue
        if any(np.linalg.norm(np.array(p) - np.array(TARGETS[n])) < 0.11
               for n, p in pos.items()):
            continue
        return pos


if __name__ == "__main__":
    rng = random.Random(20261224)
    planner = GeminiPlanner()
    results = []
    for i, scenario in enumerate(SCENARIOS, 1):
        positions = random_positions(rng)
        env = RobotEnv(cube_positions=positions)
        calls_before = planner.calls
        t0 = time.time()
        try:
            r = run_agent(env, planner, INSTRUCTION, inject=INJECT[scenario])
        except Exception as e:  # record, don't crash the whole evaluation
            r = {"success": False, "error": f"{type(e).__name__}: {e}",
                 "failures": 0, "replans": 0, "events": []}
        r.update({"trial": i, "scenario": scenario, "positions": positions,
                  "llm_calls": planner.calls - calls_before,
                  "wall_sec": round(time.time() - t0, 1),
                  "sim_sec": round(env.t, 1)})
        results.append(r)
        print(f"trial {i:2d} {scenario:6s} success={r['success']} "
              f"failures={r['failures']} replans={r['replans']} "
              f"llm_calls={r['llm_calls']} wall={r['wall_sec']}s", flush=True)

    failure_trials = [r for r in results if r["scenario"] != "normal"]
    summary = {
        "trials": len(results),
        "successes": sum(r["success"] for r in results),
        "failure_trials": len(failure_trials),
        "recovery_successes": sum(r["success"] for r in failure_trials),
        "total_llm_calls": planner.calls,
        "usage": planner.usage,
        "model": planner.model,
        "cost_yen": 0,
    }
    print("\nSUMMARY", json.dumps(summary, ensure_ascii=False))
    with open("evaluation_results.json", "w") as f:
        json.dump({"summary": summary, "results": results}, f,
                  indent=2, ensure_ascii=False)
