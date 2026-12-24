"""LLM planner: natural-language instruction + state -> JSON skill plan.

The LLM only decomposes the task and replans after failures. It never
outputs joint commands; every plan is checked by executor.validate_plan
before anything moves. API key comes from the GEMINI_API_KEY environment
variable and is never logged.
"""
import json, os, re, time, urllib.request, urllib.error
from executor import validate_plan

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
API_BASE = "https://generativelanguage.googleapis.com/v1beta"

SYSTEM = """あなたはロボットアームのタスクプランナです。
使えるスキルは次の2つだけです。
- {"skill": "grasp", "object": "<対象>"} : 対象キューブを掴んで持ち上げる
- {"skill": "place", "object": "<対象>"} : 掴んでいるキューブを色別ゾーンに置く
対象は red_cube / blue_cube / green_cube のいずれかです。
grasp の直後に同じ対象の place が必要です。一度に掴めるのは1個だけです。
すでに目標ゾーンにあるキューブは操作不要です。
出力は次のJSONだけにしてください。説明文やコードフェンスは不要です。
{"plan": [{"skill": "grasp", "object": "red_cube"}, {"skill": "place", "object": "red_cube"}], "reason": "理由を一文で"}"""


class GeminiPlanner:
    def __init__(self, model=DEFAULT_MODEL, api_key=None):
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.calls = 0
        self.usage = {"prompt_tokens": 0, "output_tokens": 0}
        self.history = []

    def _call(self, prompt):
        url = f"{API_BASE}/models/{self.model}:generateContent"
        body = json.dumps({
            "systemInstruction": {"parts": [{"text": SYSTEM}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0,
                                 "responseMimeType": "application/json"},
        }).encode()
        req = urllib.request.Request(url, data=body, method="POST", headers={
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        })
        for attempt, wait in enumerate([0, 5, 15, 30]):
            if wait:
                time.sleep(wait)
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = json.load(r)
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:300]
                if e.code in (429, 503) and attempt < 3:
                    continue  # transient: rate limit / high demand
                raise RuntimeError(f"Gemini API HTTP {e.code}: {body}") from e
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                if attempt < 3:
                    continue  # transient connection failure
                raise RuntimeError(f"Gemini API connection failed: {e}") from e
        self.calls += 1
        usage = data.get("usageMetadata", {})
        self.usage["prompt_tokens"] += usage.get("promptTokenCount", 0)
        self.usage["output_tokens"] += usage.get("candidatesTokenCount", 0)
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        self.history.append({"prompt": prompt, "response": text})
        return text

    @staticmethod
    def _parse(text):
        text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
        obj = json.loads(text)
        return obj["plan"], obj.get("reason", "")

    def _plan_with_retry(self, prompt, max_retries=2):
        feedback = ""
        for _ in range(max_retries + 1):
            text = self._call(prompt + feedback)
            try:
                plan, reason = self._parse(text)
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                feedback = f"\n前回の出力はJSONとして読めませんでした({e})。JSONだけを出力してください。"
                continue
            errors = validate_plan(plan)
            if not errors:
                return plan, reason
            feedback = ("\n前回の計画は検証で棄却されました: " + "; ".join(errors)
                        + "。修正した計画をJSONだけで出力してください。")
        raise RuntimeError("LLM plan failed validation after retries")

    def plan(self, instruction, state):
        prompt = (f"指示: {instruction}\n現在の状態: {json.dumps(state, ensure_ascii=False)}\n"
                  "指示を達成する計画を作ってください。")
        return self._plan_with_retry(prompt)

    def replan(self, instruction, state, failure):
        prompt = (f"指示: {instruction}\n実行中に失敗が発生しました: "
                  f"{json.dumps(failure, ensure_ascii=False)}\n"
                  f"現在の状態: {json.dumps(state, ensure_ascii=False)}\n"
                  "残りのタスクを達成する修正計画を作ってください。"
                  "すでに目標ゾーンにあるキューブは操作不要です。")
        return self._plan_with_retry(prompt)
