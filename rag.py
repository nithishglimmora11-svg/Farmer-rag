"""
Step 2: Retrieval + answer generation with Gemini.

Question -> embed -> retrieve top-k chunks -> (threshold check) -> Gemini -> answer + citations
Run:  python rag.py "PM-KISAN la evlo panam kidaikum?"
      python rag.py            (interactive mode)
"""
import os
import re
import sys
import time

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

load_dotenv()  # reads GEMINI_API_KEY from the .env file

DB_DIR = "chroma_db"
COLLECTION = "farmer_schemes"
EMBED_MODEL = "intfloat/multilingual-e5-base"
# Measured with check_gemini.py on 2026-12-04: 3.6 answered in ~1 s; 3.8 and 3.7 were overloaded (503/504).
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
# If the main model fails, try these in order
FALLBACK_MODELS = ["gemini-3.8-flash", "gemini-3.7-flash"]
TOP_K = 4
MIN_SIMILARITY = 0.82  # English: below this we refuse. Tune with the evaluation set.
# Tamil questions match English documents less strongly, so they get a lower threshold.
MIN_SIMILARITY_TAMIL = 0.78  # placeholder: tune with the evaluation set
NOT_FOUND_EN = "I could not find this in the official documents."
NOT_FOUND_TA = "அதிகாரப்பூர்வ ஆவணங்களில் இதற்கான பதில் கிடைக்கவில்லை."
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")


def is_tamil(text: str) -> bool:
    return bool(_TAMIL_RE.search(text))


def threshold_for(question: str) -> float:
    return MIN_SIMILARITY_TAMIL if is_tamil(question) else MIN_SIMILARITY


# Translate Tamil questions to English before searching (the documents are English).
# Switch off with:  $env:TRANSLATE_QUERY="0"   (or evaluate.py --no-translate) to compare.
TRANSLATE_TAMIL = os.getenv("TRANSLATE_QUERY", "1") == "1"
_TRANSLATE_PROMPT = (
    "Translate this farmer's question into clear, simple English. "
    "Keep scheme names such as PM-KISAN or PMFBY unchanged. "
    "Output only the English question, nothing else.\n\nQuestion: "
)


_translation_cache = {}


def _translate_to_english(text: str):
    """Return an English version of the question, or None if every model failed."""
    if text in _translation_cache:
        return _translation_cache[text]
    cfg = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
    )
    for model_name in [GEMINI_MODEL] + FALLBACK_MODELS:
        try:
            r = _client.models.generate_content(
                model=model_name, contents=_TRANSLATE_PROMPT + text, config=cfg
            )
            out = (r.text or "").strip()
            if out:
                _translation_cache[text] = out
                return out
        except Exception:
            continue
    return None


def search_query(question: str) -> str:
    """The text we actually search with: English translation for Tamil, else unchanged."""
    if TRANSLATE_TAMIL and is_tamil(question):
        return _translate_to_english(question) or question  # fall back to the Tamil text
    return question

SYSTEM_PROMPT = """You are an assistant that helps Indian farmers understand government schemes.

Rules:
1. Answer ONLY using the CONTEXT provided. Never use outside knowledge.
2. If the context contains part of the answer, give that part and clearly say what it does not cover. Only if the context has nothing relevant to the question, reply with the tag [NOT_FOUND] followed by the sentence "I could not find this in the official documents." written in the user's language. Never guess.
3. Reply in the same language as the question (Tamil or English).
4. Keep the answer short and simple. Use bullet points for eligibility or steps.
5. Never invent amounts, dates, or eligibility rules.
6. After each fact, cite its source like [source file, page N]."""

_model = SentenceTransformer(EMBED_MODEL)
_col = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)
try:  # fail fast: 12 s timeout per call, no hidden SDK retries
    _http = types.HttpOptions(timeout=12000, retry_options=types.HttpRetryOptions(attempts=1))
except Exception:  # older SDK without retry options
    _http = types.HttpOptions(timeout=12000)
_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=_http)


def retrieve(question: str, k: int = TOP_K):
    """Return the top-k chunks with similarity scores."""
    q_emb = _model.encode([f"query: {question}"], normalize_embeddings=True).tolist()
    res = _col.query(query_embeddings=q_emb, n_results=k)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "similarity": round(1 - dist, 3),  # cosine distance -> similarity
        })
    return hits


def _generate(prompt: str):
    """Call Gemini. On any failure go straight to the next model (no waiting).
    Returns (response, info) where info says which model answered and which failed."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        # Gemini 3.x ignores temperature; LOW thinking = faster, more direct answers
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
    )
    failed = []
    for model_name in [GEMINI_MODEL] + FALLBACK_MODELS:
        t = time.time()
        try:
            resp = _client.models.generate_content(
                model=model_name, contents=prompt, config=config
            )
            return resp, {"model": model_name, "failed": failed}
        except Exception as e:
            secs = round(time.time() - t, 1)
            failed.append((model_name, secs, str(e)[:80]))
            print(f"[info] {model_name} failed after {secs}s ({str(e)[:80]}), trying next model...")
    raise RuntimeError(f"All Gemini models failed: {failed}")


def answer(question: str, k: int = TOP_K):
    t0 = time.time()
    search_q = search_query(question)  # English text for Tamil questions
    t1 = time.time()
    hits = retrieve(search_q, k)
    t2 = time.time()

    # Hallucination guard: if even the best chunk is weak, don't call the LLM
    if not hits or hits[0]["similarity"] < threshold_for(search_q):
        return {
            "answer": NOT_FOUND_TA if is_tamil(question) else NOT_FOUND_EN,
            "sources": [],
            "hits": hits,
            "refused": True,
            "search_query": search_q,
            "timings": {"translate_s": round(t1 - t0, 1), "search_s": round(t2 - t1, 1), "gemini_s": 0.0},
            "model_info": None,
        }

    context = "\n\n".join(
        f"[{h['source']}, page {h['page']}]\n{h['text']}" for h in hits
    )
    prompt = f"CONTEXT:\n{context}\n\nQUESTION: {question}"

    resp, info = _generate(prompt)
    t3 = time.time()
    text = (resp.text or "").strip()
    refused_by_llm = text.startswith("[NOT_FOUND]")
    if refused_by_llm:
        # Use our fixed message so the language always matches the question
        text = NOT_FOUND_TA if is_tamil(question) else NOT_FOUND_EN
    return {
        "answer": text,
        "sources": [] if refused_by_llm else sorted({(h["source"], h["page"]) for h in hits}),
        "hits": hits,
        "refused": refused_by_llm,
        "search_query": search_q,
        "timings": {"translate_s": round(t1 - t0, 1), "search_s": round(t2 - t1, 1), "gemini_s": round(t3 - t2, 1)},
        "model_info": info,
    }


def show(result):
    print("\nANSWER:\n" + result["answer"])
    if result["sources"]:
        print("\nSOURCES:")
        for s, p in result["sources"]:
            print(f"  - {s}, page {p}")
    print("\n(Retrieval scores:", [h["similarity"] for h in result["hits"]], ")\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(answer(" ".join(sys.argv[1:])))
    else:
        while True:
            q = input("Ask (or 'quit'): ").strip()
            if q.lower() in {"quit", "exit", ""}:
                break
            show(answer(q))