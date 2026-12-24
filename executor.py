"""Plan validation + execution loop with failure detection and recovery.

A plan is a list of skill dicts, e.g.
  [{"skill": "grasp", "object": "red_cube"},
   {"skill": "place", "object": "red_cube"}]
The rule-based planner here is the fallback; the LLM planner will emit the
same format, so validation/execution/recovery stay identical either way.
"""
from robot_env import CUBES, TARGETS

SKILLS = {"grasp", "place"}


def validate_plan(plan):
    errors = []
    if not isinstance(plan, list) or not plan:
        return ["plan must be a non-empty list"]
    holding = None
    for i, step in enumerate(plan):
        if not isinstance(step, dict):
            errors.append(f"step {i}: not a dict"); continue
        skill, obj = step.get("skill"), step.get("object")
        if skill not in SKILLS:
            errors.append(f"step {i}: unknown skill {skill!r}")
        if obj not in CUBES:
            errors.append(f"step {i}: unknown object {obj!r}")
        if skill == "grasp":
            if holding is not None:
                errors.append(f"step {i}: grasp while holding {holding}")
            holding = obj
        if skill == "place":
            if holding != obj:
                errors.append(f"step {i}: place {obj} but holding {holding}")
            holding = None
    return errors


def rule_plan(objects):
    plan = []
    for obj in objects:
        plan += [{"skill": "grasp", "object": obj},
                 {"skill": "place", "object": obj}]
    return plan


def execute(env, plan, max_retries=3, inject=None):
    """Execute plan; on grasp/place failure, re-observe and retry the step.

    inject: optional dict for failure injection in experiments, e.g.
      {"grasp_offset_first": (0.045, 0.0)}  first grasp is offset
      {"drop_first_carry": True}            cube dropped during first carry
    Returns a result dict with success/recovery counts and the event log.
    """
    errors = validate_plan(plan)
    if errors:
        return {"success": False, "validation_errors": errors}
    inject = inject or {}
    events, recoveries, failures = [], 0, 0
    first_grasp = first_place = True

    for step in plan:
        skill, obj = step["skill"], step["object"]
        done = False
        for attempt in range(1, max_retries + 1):
            if skill == "grasp":
                offset = (0.0, 0.0)
                if first_grasp and "grasp_offset_first" in inject and attempt == 1:
                    offset = inject["grasp_offset_first"]
                ok = env.grasp(obj, offset=offset)
                first_grasp = False
                if not ok:
                    failures += 1
                    events.append({"event": "grasp_failed", "object": obj,
                                   "attempt": attempt,
                                   "observed": env.observe()["cubes"][obj]})
                    if attempt < max_retries:
                        recoveries += 1
                        events.append({"event": "replan",
                                       "reason": "re-observe cube position and re-grasp",
                                       "object": obj})
                    continue
                done = True
            else:  # place
                if first_place and inject.get("drop_first_carry") and attempt == 1:
                    env.drop_cube(obj)
                    failures += 1
                    events.append({"event": "drop_detected", "object": obj,
                                   "observed": env.observe()["cubes"][obj]})
                    # recovery: pick it up again, then place
                    recoveries += 1
                    events.append({"event": "replan",
                                   "reason": "cube dropped; re-grasp at observed position",
                                   "object": obj})
                    if not env.grasp(obj):
                        continue
                first_place = False
                ok = env.place(obj)
                if not ok:
                    failures += 1
                    events.append({"event": "place_failed", "object": obj,
                                   "attempt": attempt,
                                   "observed": env.observe()["cubes"][obj]})
                    if attempt < max_retries:
                        recoveries += 1
                        if env.grasp(obj):
                            continue
                    continue
                done = True
            if done:
                events.append({"event": f"{skill}_ok", "object": obj,
                               "attempt": attempt})
                break
        if not done:
            return {"success": False, "failed_step": step, "events": events,
                    "failures": failures, "recoveries": recoveries}

    all_ok = all(env.at_target(o) for o in {s["object"] for s in plan})
    return {"success": bool(all_ok), "events": events,
            "failures": failures, "recoveries": recoveries,
            "final_state": env.observe()}
