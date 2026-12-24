"""End-to-end demo: Gemini planner + MuJoCo Franka + failure recovery.

Usage: GEMINI_API_KEY=<key> python run_llm_demo.py
Free-tier key is enough; the key is read from the environment only.
"""
import json, time
from robot_env import RobotEnv
from planner import GeminiPlanner
from agent import run_agent

INSTRUCTION = "赤・青・緑のキューブを、それぞれ同じ色のゾーンに仕分けてください。"


def trial(name, planner, inject=None):
    env = RobotEnv(record=True)
    t0 = time.time()
    result = run_agent(env, planner, INSTRUCTION, inject=inject)
    result["trial"] = name
    result["wall_sec"] = round(time.time() - t0, 1)
    print(f"\n{name}: success={result['success']} failures={result['failures']} "
          f"replans={result['replans']} wall={result['wall_sec']}s")
    for e in result["events"]:
        print("   ", json.dumps(e, ensure_ascii=False))
    return result


if __name__ == "__main__":
    planner = GeminiPlanner()
    print(f"model={planner.model}")
    results = [
        trial("llm_normal", planner),
        trial("llm_grasp_offset_recovery", planner,
              inject={"grasp_offset_first": (0.045, 0.0)}),
        trial("llm_drop_recovery", planner,
              inject={"drop_first_carry": True}),
    ]
    print(f"\nLLM calls={planner.calls} usage={planner.usage}")
    ok = sum(r["success"] for r in results)
    print(f"{ok}/{len(results)} trials succeeded")
    with open("llm_demo_results.json", "w") as f:
        json.dump({"model": planner.model, "llm_calls": planner.calls,
                   "usage": planner.usage, "results": results},
                  f, indent=2, ensure_ascii=False)
