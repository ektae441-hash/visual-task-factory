"""Model adapters. Any object with ask(prompt, image_path=None, meta=None) -> str | None works.
Return None only when the API itself failed (that chart is then skipped, never scored as a model error).

MockModel   - simulated AI whose vision gets worse with difficulty. Tests the pipeline offline.
              Its numbers are NOT real AI results.
GeminiModel - real model through the Gemini REST API (needs GEMINI_API_KEY). Responses are cached
              on disk, so an interrupted run resumes without repeating (or paying for) any call.
"""
import base64
import hashlib
import json
import os
import random
import time

import requests

from .questions import LABEL_Q, answer_from_values

API = "https://generativelanguage.googleapis.com/v1beta"


class MockModel:
    name = "mock-simulated-model"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def _read(self, meta):
        sigma = 1.0 + 1.6 * (meta["level"] - 1)
        return [v + self.rng.gauss(0, sigma) for v in meta["values"]]

    def _wrong(self, q, labels, ans):
        if q["type"] in LABEL_Q:
            return self.rng.choice([l for l in labels if l != ans])
        if q["type"] == "count_above":
            return str(max(0, int(ans) + self.rng.choice([-1, 1])))
        return "no" if ans == "yes" else "yes"

    def ask(self, prompt, image_path=None, meta=None):
        labels, level, probe = meta["labels"], meta["level"], meta["probe"]
        if probe == "A":
            return json.dumps({l: round(v, 1) for l, v in zip(labels, self._read(meta))})
        q = meta["q"]
        if probe == "Q_txt":  # clean text reasoning: almost always right
            ans = answer_from_values(q, labels, meta["values"])
            return self._wrong(q, labels, ans) if self.rng.random() < 0.02 else ans
        # image question: noisy reading + a position-bias shortcut that grows with level
        if q["type"] in LABEL_Q and self.rng.random() < 0.02 * (level - 1):
            return labels[0]
        return answer_from_values(q, labels, self._read(meta))


class GeminiModel:
    def __init__(self, model="gemini-2.5-flash", api_key=None, rpm=12, cache_path=None):
        self.name = model
        self.key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise RuntimeError("Set GEMINI_API_KEY (free key: aistudio.google.com)")
        self.pause = 60.0 / rpm
        self.cache, self.cache_path = {}, cache_path
        if cache_path and os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    try:
                        d = json.loads(line)
                        self.cache[d["k"]] = d["v"]
                    except Exception:
                        pass

    def _key(self, prompt, image_path):
        h = hashlib.sha1((self.name + "|" + prompt).encode())
        if image_path:
            with open(image_path, "rb") as f:
                h.update(f.read())
        return h.hexdigest()

    def ask(self, prompt, image_path=None, meta=None):
        k = self._key(prompt, image_path)
        if k in self.cache:
            return self.cache[k]
        parts = [{"text": prompt}]
        if image_path:
            with open(image_path, "rb") as f:
                parts.insert(0, {"inline_data": {"mime_type": "image/png",
                                                 "data": base64.b64encode(f.read()).decode()}})
        url = f"{API}/models/{self.name}:generateContent"
        body = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0}}
        for attempt in range(6):
            try:
                r = requests.post(url, json=body, headers={"x-goog-api-key": self.key}, timeout=90)
            except requests.RequestException:
                time.sleep(2 * 2 ** attempt)
                continue
            if r.status_code == 200:
                try:
                    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                except (KeyError, IndexError):
                    text = ""  # model answered nothing (e.g. safety block): counts as a wrong/unparsed answer
                self.cache[k] = text
                if self.cache_path:
                    with open(self.cache_path, "a") as f:
                        f.write(json.dumps({"k": k, "v": text}) + "\n")
                time.sleep(self.pause)
                return text
            if r.status_code in (400, 401, 403, 404):
                raise RuntimeError(f"Gemini API error {r.status_code}: {r.text[:300]}  "
                                   f"(wrong key or model name? run with --list-models)")
            time.sleep(2 * 2 ** attempt)  # 429 / 5xx: back off and retry
        return None


def list_gemini_models(api_key=None):
    key = api_key or os.environ.get("GEMINI_API_KEY")
    r = requests.get(f"{API}/models?pageSize=200", headers={"x-goog-api-key": key}, timeout=60)
    r.raise_for_status()
    return [m["name"].split("/")[-1] for m in r.json().get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])]
