# Autonomous Physical AI Simulation

LLMエージェントによる自律的なロボット行動・失敗復旧システム。
MuJoCo上のFranka Pandaが、自然言語の指示を受けて色付きキューブを仕分けし、
把持失敗や落下が起きても、失敗を検出してLLMが再計画し、自律的に復旧します。

Physical AI応用2講座 最終課題「AI×ロボティクスによる創造的タスクの実現」向けに開発しました。

## 仕組み

```
自然言語の指示 + 現在の状態(JSON)
        │
        ▼
LLMプランナ (Gemini 3.5 Flash-Lite) ── JSONスキル計画を生成
        │
        ▼
検証層 ── スキル名・対象物・順序・作業空間をチェック。不正な計画は棄却し再生成
        │
        ▼
決定的スキル (move_to / grasp / place) ── 減衰最小二乗IK + 位置制御
        │
        ▼
失敗検出 (把持判定・落下検出) ── 失敗したら状態と失敗内容をLLMへ返し再計画
```

設計の要点は役割分担です。LLMはタスク分解・行動選択・再計画だけを担当し、
低レベルの連続制御には関与しません。物理動作は検証可能な決定的スキルが担うため、
LLMの出力がそのまま危険な動作につながることはありません。

## 結果（2026-12-24時点）

| 実験 | 結果 |
|---|---|
| 把持ゲート検証（5位置で把持・配置） | 5/5成功、最終誤差約5〜6mm |
| ルールベース仕分け＋失敗復旧（4試行） | 4/4成功、復旧2/2 |
| LLMプランナ接続（通常／把持ずれ／落下） | 3/3成功、LLM呼び出し5回 |
| 評価実験（ランダム配置10試行×2回） | 15/20成功。失敗5件はすべてGemini API一時障害で、API応答試行は15/15成功 |

OSSのみで構成し、GPUは不要です。

## 実行方法

```bash
pip install -r requirements.txt
python setup_model.py  # Frankaモデルを取得（初回のみ）

# ルールベースの実験（APIキー不要）
python run_experiments.py

# LLMプランナでのデモ（無料枠キーで可）
export GEMINI_API_KEY=<your key>
python run_llm_demo.py

# 評価実験10回
python run_evaluation.py

# デモ動画生成（ヘッドレスLinuxでは仮想ディスプレイ経由）
xvfb-run -a python make_video.py --scenario drop --planner llm
```

## ファイル構成

- `robot_env.py` — MuJoCo環境と決定的スキル、状態取得、把持判定
- `planner.py` — LLMプランナ（JSON計画生成、検証棄却時の再生成、API再試行）
- `executor.py` — 計画検証とルールベース実行ループ（代替プランナ）
- `agent.py` — 自律ループ（計画→実行→失敗検出→再計画）
- `run_experiments.py` / `run_llm_demo.py` / `run_evaluation.py` — 実験
- `make_video.py` — 指示・ログ重ね表示つきデモ動画生成
- `setup_model.py` — Franka Pandaモデル取得（下記出典、初回のみ実行）
- `models/franka_panda/` — 取得したモデル（panda.xml等）
- `DEVLOG.md` — 開発記録

## 出典・ライセンス

- Franka Emika Pandaモデル: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  （Google DeepMind、Apache License 2.0。`models/franka_panda/LICENSE`参照）
- MuJoCo: Apache License 2.0
- 本リポジトリの自作コード: MIT License

## 制限と今後の展望

- 状態取得はシミュレータ真値。カメラ画像からの認識（YOLO等）への置換が次の段階
- LLM APIの一時障害時は再試行で吸収するが、完全オフライン化には
  ローカルLLMまたはルールベース代替への自動切替が有効
- 将来的にはVLAモデルや公開ロボット操作データセット（AIRoA等）との接続を検討
