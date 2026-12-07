"""
Times each Gemini model with a tiny prompt, so you can see which one is fast and healthy.
Does NOT load the embedding model, so it starts quickly.

Run:  python check_gemini.py
"""
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash"]
ROUNDS = 2

try:
    http = types.HttpOptions(timeout=30000, retry_options=types.HttpRetryOptions(attempts=1))
except Exception:
    http = types.HttpOptions(timeout=30000)
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=http)
cfg = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level="LOW"))

print(f"{'model':20s} {'round':5s} {'seconds':8s} result")
for model in MODELS:
    for i in range(1, ROUNDS + 1):
        t = time.time()
        try:
            r = client.models.generate_content(
                model=model, contents="Reply with the single word: OK", config=cfg
            )
            status = "ok: " + (r.text or "").strip()[:20]
        except Exception as e:
            status = "FAILED: " + str(e)[:90]
        print(f"{model:20s} {i:<5d} {time.time() - t:<8.1f} {status}")