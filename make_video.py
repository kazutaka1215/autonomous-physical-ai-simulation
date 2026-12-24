"""Render a demo video (MP4) with instruction + agent event log overlay.

Must run under a virtual display on headless Linux:
  xvfb-run -a python make_video.py --scenario drop --planner llm
Scenarios: normal | offset (grasp failure) | drop (cube dropped)
Planner:   llm (Gemini, needs GEMINI_API_KEY) | rule (offline fallback)
"""
import argparse, json
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio

from robot_env import RobotEnv
from agent import run_agent
from executor import rule_plan

INSTRUCTION = "赤・青・緑のキューブを、それぞれ同じ色のゾーンに仕分けてください。"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
W, H = 960, 720  # default; override with --width/--height


class RulePlanner:
    calls = 0
    usage = {"prompt_tokens": 0, "output_tokens": 0}
    def plan(self, instruction, state):
        return rule_plan(["red_cube", "blue_cube", "green_cube"]), "ルールベース計画"
    def replan(self, instruction, state, failure):
        remaining = [o for o in ["red_cube", "blue_cube", "green_cube"]
                     if not (abs(state["cubes"][o][0] - state["targets"][o][0]) < 0.07
                             and abs(state["cubes"][o][1] - state["targets"][o][1]) < 0.07)]
        return rule_plan(remaining), "失敗を検出。再観測して残りを再計画"


def event_lines(events, t, planner_label="LLM"):
    lines = []
    for e in events:
        if e.get("t", 0) > t:
            continue
        if e["event"] == "initial_plan":
            lines.append(f"[{e['t']:>4.1f}s] {planner_label}計画: {e['reason'][:48]}")
        elif e["event"] == "grasp_ok":
            lines.append(f"[{e['t']:>4.1f}s] 把持成功: {e['object']}")
        elif e["event"] == "place_ok":
            lines.append(f"[{e['t']:>4.1f}s] 配置成功: {e['object']}")
        elif e["event"] == "failure_detected":
            lines.append(f"[{e['t']:>4.1f}s] 失敗検出: {e['type']} ({e['object']})")
        elif e["event"] == "replan":
            lines.append(f"[{e['t']:>4.1f}s] {planner_label}再計画: {e['reason'][:48]}")
    return lines[-4:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="drop",
                    choices=["normal", "offset", "drop"])
    ap.add_argument("--planner", default="llm", choices=["llm", "rule"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--width", type=int, default=W)
    ap.add_argument("--height", type=int, default=H)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    out = args.out or f"demo_{args.scenario}.mp4"
    inject = {"normal": None,
              "offset": {"grasp_offset_first": (0.045, 0.0)},
              "drop": {"drop_first_carry": True}}[args.scenario]
    if args.planner == "llm":
        from planner import GeminiPlanner
        planner = GeminiPlanner()
    else:
        planner = RulePlanner()

    env = RobotEnv()
    renderer = mujoco.Renderer(env.model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.42, 0.0, 0.18]
    cam.distance = 1.55
    cam.azimuth = 125
    cam.elevation = -28
    frames = []  # (t, image)

    def capture(e):
        renderer.update_scene(e.data, camera=cam)
        frames.append((round(e.t, 2), renderer.render().copy()))

    env.frame_every = max(1, round(1 / (args.fps * env.model.opt.timestep)))
    env.frame_callback = capture
    result = run_agent(env, planner, INSTRUCTION, inject=inject)
    env.frame_callback = None
    capture(env)
    print(f"success={result['success']} frames={len(frames)} sim={env.t:.1f}s")

    font = ImageFont.truetype(FONT, 19)
    font_small = ImageFont.truetype(FONT, 17)
    writer = imageio.get_writer(out, fps=args.fps, codec="libx264",
                                quality=8, macro_block_size=16)
    for t, img in frames:
        im = Image.fromarray(img)
        draw = ImageDraw.Draw(im, "RGBA")
        draw.rectangle([0, 0, args.width, 44], fill=(0, 0, 0, 170))
        draw.text((14, 9), f"指示: {INSTRUCTION}", font=font, fill=(255, 255, 255))
        raw = event_lines(result["events"], t, "LLM" if args.planner == "llm" else "ルール")
        lines = []
        for ev in raw:
            line = ev
            while draw.textlength(line, font=font_small) > int(args.width * 0.80) and len(line) > 10:
                cut = len(line)
                while cut > 10 and draw.textlength(line[:cut], font=font_small) > int(args.width * 0.80):
                    cut -= 1
                lines.append(line[:cut]); line = "  " + line[cut:]
            lines.append(line)
        lines = lines[-5:]
        if lines:
            y0 = args.height - 24 * len(lines) - 14
            draw.rectangle([0, y0 - 6, args.width, args.height], fill=(0, 0, 0, 170))
            for i, line in enumerate(lines):
                color = (255, 120, 120) if "失敗" in line else (255, 255, 255)
                draw.text((14, y0 + i * 24), line, font=font_small, fill=color)
        writer.append_data(np.asarray(im))
    writer.close()
    with open(out.replace(".mp4", "_result.json"), "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
