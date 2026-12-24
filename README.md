# Autonomous Physical AI Simulation

LLMエージェントによる自律的なロボット行動・失敗復旧システム。

MuJoCo上のFranka Pandaが、自然言語の指示を受けて色付きキューブを仕分けし、
把持失敗や落下が起きても、失敗を検出してLLMが再計画し、自律的に復旧します。

Physical AI応用2講座 最終課題「AI×ロボティクスによる創造的タスクの実現」向けに開発しました。

## 仕組み

1. LLM（Gemini 3.5 Flash-Lite）が指示と現在の状態からJSONスキル計画を生成
2. 検証層が計画をチェックし、不正な計画は棄却して再生成
3. 決定的スキル（IK + 位置制御）が移動・把持・配置を実行
4. 失敗を検出したら、状態と失敗内容をLLMへ返して再計画

LLMはタスク分解と再計画だけを担当し、低レベルの制御は決定的スキルが担います。

## 結果

- 把持・配置の基本検証: 5/5成功
- 仕分け＋失敗復旧: 4/4成功、復旧2/2
- LLMプランナ接続（通常／把持ずれ／落下）: 3/3成功
- 評価実験（ランダム配置10試行×2回）: 15/20成功
  （失敗5件はAPI一時障害で、API応答試行は15/15成功）

## 実行方法

```bash
pip install -r requirements.txt
python setup_model.py  # Frankaモデルを取得（初回のみ）

python run_experiments.py   # ルールベース実験（APIキー不要）

export GEMINI_API_KEY=<your key>
python run_llm_demo.py      # LLMプランナでのデモ
python run_evaluation.py    # 評価実験10回
```

動画生成は `make_video.py`（ヘッドレスLinuxでは `xvfb-run -a` 経由）。

## 主なファイル

- `robot_env.py` — MuJoCo環境と決定的スキル
- `planner.py` — LLMプランナ
- `executor.py` — 計画検証とルールベース実行
- `agent.py` — 自律ループ（計画→実行→失敗検出→再計画）

## 出典

- Franka Emika Pandaモデル: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)（Apache License 2.0）
- MuJoCo: Apache License 2.0
- 自作コード: MIT License

## 制限

状態取得はシミュレータ真値で、カメラ認識は未実装です。
今後は物体検出への置換や、VLA・公開データセットとの接続を検討しています。
