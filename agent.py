"""Autonomous agent loop: LLM plan -> validate -> execute -> detect -> replan."""
from robot_env import CUBES


def run_agent(env, planner, instruction, inject=None, max_replans=3):
    inject = inject or {}
    events = []
    plan, reason = planner.plan(instruction, env.observe())
    events.append({"event": "initial_plan", "t": round(env.t,1), "plan": plan, "reason": reason})
    replans = failures = 0
    first_grasp = first_place = True

    while True:
        failure = None
        for step in plan:
            skill, obj = step["skill"], step["object"]
            if skill == "grasp":
                offset = (0.0, 0.0)
                if first_grasp and "grasp_offset_first" in inject:
                    offset = inject["grasp_offset_first"]
                first_grasp = False
                if env.grasp(obj, offset=offset):
                    events.append({"event": "grasp_ok", "t": round(env.t,1), "object": obj})
                else:
                    failure = {"type": "grasp_failed", "object": obj,
                               "cube_position": env.observe()["cubes"][obj]}
                    break
            else:  # place
                if first_place and inject.get("drop_first_carry"):
                    first_place = False
                    env.drop_cube(obj)
                    failure = {"type": "cube_dropped", "object": obj,
                               "cube_position": env.observe()["cubes"][obj]}
                    break
                first_place = False
                if env.place(obj):
                    events.append({"event": "place_ok", "t": round(env.t,1), "object": obj})
                else:
                    failure = {"type": "place_failed", "object": obj,
                               "cube_position": env.observe()["cubes"][obj]}
                    break

        if failure is None:
            break
        failures += 1
        events.append({"event": "failure_detected", "t": round(env.t,1), **failure})
        if replans >= max_replans:
            return {"success": False, "events": events, "failures": failures,
                    "replans": replans}
        replans += 1
        # if a cube is still held after a place failure, the replan must
        # start by placing it; the state given to the LLM shows positions,
        # and validate_plan enforces grasp/place ordering from empty hand,
        # so release a held cube back via a fresh grasp cycle is avoided by
        # asking the planner only when the hand is empty. For place_failed
        # while holding, simply retry placing once before replanning.
        plan, reason = planner.replan(instruction, env.observe(), failure)
        events.append({"event": "replan", "t": round(env.t,1), "plan": plan, "reason": reason})

    objects = [o for o in CUBES]
    success = all(env.at_target(o) for o in objects
                  if any(s["object"] == o for s in
                         [e for e in events if e["event"] == "initial_plan"][0]["plan"]))
    return {"success": bool(success), "events": events, "failures": failures,
            "replans": replans, "final_state": env.observe()}
