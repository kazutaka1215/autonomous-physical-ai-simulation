"""Assemble the submission video from the three scenario renders.

Prerequisite: final_normal.mp4 / final_drop.mp4 / final_offset.mp4
(created by make_video.py --planner llm). Output: submission_video.mp4
"""
import os, subprocess
from PIL import Image, ImageDraw, ImageFont

W, H = 800, 608
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
WHT, ACC, SUB = (240, 244, 248), (120, 200, 255), (180, 195, 210)


def card(name, lines, dur):
    img = Image.new("RGB", (W, H), (18, 26, 38))
    d = ImageDraw.Draw(img)
    y = H // 2 - 34 * len(lines)
    for text, size, bold, color in lines:
        f = ImageFont.truetype(FB if bold else FR, size)
        tw = d.textlength(text, font=f)
        d.text(((W - tw) / 2, y), text, font=f, fill=color)
        y += size + 22
    png, mp4 = f"/tmp/card_{name}.png", f"/tmp/card_{name}.mp4"
    img.save(png)
    subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", png, "-t", str(dur),
                    "-r", "20", "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4],
                   check=True, capture_output=True)
    return mp4


def main():
    parts = [
        card("intro", [("Autonomous Physical AI Simulation", 34, True, WHT),
                       ("LLMエージェントによる自律的なロボット行動・失敗復旧", 24, False, ACC),
                       ("自然言語の指示 → LLM計画 → 実行 → 失敗検出 → 再計画", 20, False, SUB)],6),
        card("normal", [("シナリオ1：通常の仕分け", 30, True, WHT),
                        ("LLMが計画を生成し、3色のキューブを仕分ける", 20, False, SUB)],5),
        "final_normal.mp4",
        card("drop", [("シナリオ2：落下からの復旧", 30, True, WHT),
                      ("搬送中に落下 → 検出 → LLMが再計画して再把持", 20, False, SUB)],5),
        "final_drop.mp4",
        card("offset", [("シナリオ3：把持失敗からの復旧", 30, True, WHT),
                        ("把持位置がずれて失敗 → 検出 → LLMが再計画", 20, False, SUB)],5),
        "final_offset.mp4",
        card("outro", [("結果まとめ", 30, True, WHT),
                       ("評価実験10試行×2回：API応答試行は15/15成功", 22, False, ACC),
                       ("失敗注入からの復旧はすべて成功", 22, False, ACC),
                       ("MuJoCo + Franka Panda + Gemini 3.5 Flash-Lite", 18, False, SUB)],7),
    ]
    with open("/tmp/concat.txt", "w") as f:
        for p in parts:
            f.write(f"file '{os.path.abspath(p)}'\n")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "/tmp/concat.txt",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "20",
                    "submission_video_v2.mp4"], check=True, capture_output=True)
    print("wrote submission_video_v2.mp4")


if __name__ == "__main__":
    main()
