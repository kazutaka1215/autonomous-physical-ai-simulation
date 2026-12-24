"""Download the Franka Panda model from MuJoCo Menagerie (Apache-2.0).

The mesh assets are not vendored in this repository; run this once:
  python setup_model.py
"""
import json, os, urllib.request

BASE = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/franka_emika_panda"
API = "https://api.github.com/repos/google-deepmind/mujoco_menagerie/contents/franka_emika_panda/assets"
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "franka_panda")


def fetch(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with urllib.request.urlopen(url) as r, open(path, "wb") as f:
        f.write(r.read())
    print(" ", os.path.relpath(path))


def main():
    for name in ["panda.xml", "LICENSE", "README.md"]:
        fetch(f"{BASE}/{name}", os.path.join(DEST, name))
    with urllib.request.urlopen(API) as r:
        assets = json.load(r)
    for a in assets:
        if a["type"] == "file":
            fetch(a["download_url"], os.path.join(DEST, "assets", a["name"]))
    print("done:", DEST)


if __name__ == "__main__":
    main()
