"""Experiment runner: normal sorting + failure-injection recovery trials."""
import json, time
from robot_env import RobotEnv
from executor import rule_plan, execute, validate_plan

OBJECTS = ["red_cube", "blue_cube", "green_cube"]


def trial(name, inject=None, positions=None):
    env = RobotEnv(cube_positions=positions, record=True)
    t0 = time.time()
    result = execute(env, rule_plan(OBJECTS), inject=inject)
    result["trial"] = name
    result["wall_sec"] = round(time.time() - t0, 1)
    result["sim_sec"] = round(env.t, 1)
    print(f"{name}: success={result['success']} failures={result.get('failures')} "
          f"recoveries={result.get('recoveries')} sim={result['sim_sec']}s "
          f"wall={result['wall_sec']}s")
    for e in result.get("events", []):
        print("   ", e)
    return result


if __name__ == "__main__":
    # validator sanity checks
    assert validate_plan(rule_plan(OBJECTS)) == []
    assert validate_plan([{"skill": "place", "object": "red_cube"}])
    assert validate_plan([{"skill": "fly", "object": "red_cube"}])
    assert validate_plan([{"skill": "grasp", "object": "purple_cube"}])
    print("validator checks passed\n")

    results = [
        trial("normal_sort"),
        trial("grasp_offset_recovery", inject={"grasp_offset_first": (0.045, 0.0)}),
        trial("drop_recovery", inject={"drop_first_carry": True}),
        trial("shifted_positions", positions={
            "red_cube": (0.44, -0.14), "blue_cube": (0.57, 0.05),
            "green_cube": (0.47, -0.02)}),
    ]
    ok = sum(r["success"] for r in results)
    print(f"\n{ok}/{len(results)} trials succeeded")
    with open("experiment_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
