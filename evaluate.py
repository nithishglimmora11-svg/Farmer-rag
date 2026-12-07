"""
Step 4: Evaluate the RAG assistant.

Metrics
  - Retrieval hit rate : was the correct source file + page (+/- tolerance) in the top-k chunks?
  - Answer correctness : does Gemini-as-judge say the answer matches the expected answer?
  - Refusal accuracy   : did the assistant refuse the unanswerable questions?
  - False refusal rate : did it wrongly refuse answerable questions?

Run:
  python evaluate.py --retrieval-only          (fast, no Gemini calls, good for tuning chunking/threshold)
  python evaluate.py --label baseline          (full run, uses Gemini for answers + judging)
"""
import argparse
import time

import pandas as pd
from google.genai import types

import rag

JUDGE_PROMPT = """You are grading an answer from a question-answering system.

QUESTION: {q}
EXPECTED ANSWER (ground truth): {expected}
SYSTEM ANSWER: {got}

Reply with exactly one word:
CORRECT   - if the system answer contains the key facts of the expected answer and does not contradict it.
INCORRECT - otherwise (missing key facts, wrong facts, or a refusal)."""


def judge(q, expected, got):
    """Use Gemini as a grader. Returns True/False, or None if every model failed."""
    prompt = JUDGE_PROMPT.format(q=q, expected=expected, got=got)
    cfg = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level="LOW"))
    for m in [rag.GEMINI_MODEL] + rag.FALLBACK_MODELS:
        try:
            r = rag._client.models.generate_content(model=m, contents=prompt, config=cfg)
            verdict = (r.text or "").upper()
            return "CORRECT" in verdict and "INCORRECT" not in verdict
        except Exception:
            continue
    return None


def page_hit(hits, source, page, tol):
    for h in hits:
        if h["source"] != source:
            continue
        if page is None:  # no page given: source match is enough
            return True
        if abs(h["page"] - page) <= tol:
            return True
    return False


def main(args):
    df = pd.read_csv(args.questions).fillna("")
    df = df[~df["question"].str.startswith("REPLACE")]  # skip unfilled template rows
    rows = []

    runs = 1 if args.retrieval_only else args.repeat  # retrieval is deterministic; Gemini answers vary
    try:
        for r, run in [(row, n) for _, row in df.iterrows() for n in range(1, runs + 1)]:
            q, typ = r["question"], r["type"]
            sq = rag.search_query(q)  # English translation for Tamil questions (unless --no-translate)
            hits = rag.retrieve(sq, k=args.k)
            out = {"id": r["id"], "run": run, "type": typ, "question": q, "search_query": sq, "error": False,
                   "top_score": hits[0]["similarity"] if hits else 0}

            if typ == "answerable":
                page = int(r["page"]) if str(r["page"]).strip().isdigit() else None
                out["retrieval_hit"] = page_hit(hits, r["source_file"], page, args.page_tol)

            if args.retrieval_only:
                out["refused"] = out["top_score"] < rag.threshold_for(sq)  # guard only
                out["correct"] = None
                out["answer"] = ""
            else:
                res = None
                for attempt in range(1, 4):  # Gemini is sometimes overloaded: retry with growing pauses
                    try:
                        res = rag.answer(q)
                        break
                    except Exception as ex:
                        print(f"   attempt {attempt}/3 failed: {str(ex)[:90]}")
                        quota = "429" in str(ex) or "RESOURCE_EXHAUSTED" in str(ex)
                        wait = 65 if quota else 10 * attempt  # quota refills per minute
                        if quota:
                            print(f"   quota limit hit: waiting {wait}s for it to refill...")
                        time.sleep(wait)
                if res is None:  # still failing: record the error and move on
                    out.update(refused=None, answer="", correct=None, error=True)
                    rows.append(out)
                    print(f"[{r['id']}.{run}] {typ:12s} ERROR (Gemini unavailable), skipped")
                    continue
                out["refused"] = res["refused"]
                out["answer"] = res["answer"]
                out["correct"] = None
                if typ == "answerable" and not res["refused"]:
                    out["correct"] = judge(q, r["expected_answer"], res["answer"])
                time.sleep(args.delay)  # be gentle with the free-tier rate limit
            rows.append(out)
            print(f"[{r['id']}.{run}] {typ:12s} score={out['top_score']:.3f} refused={out['refused']}")
    except KeyboardInterrupt:
        print("\nInterrupted: summarising the questions completed so far...")

    res_df = pd.DataFrame(rows)
    if res_df.empty:
        raise SystemExit("No questions were completed.")
    n_err = int((res_df["error"] == True).sum())  # noqa: E712
    ok_df = res_df[res_df["error"] != True].copy()  # noqa: E712
    ok_df["refused"] = ok_df["refused"].astype(bool)
    ans = ok_df[ok_df["type"] == "answerable"]
    una = ok_df[ok_df["type"] == "unanswerable"]

    print("\n========== RESULTS ==========")
    if n_err:
        print(f"WARNING: {n_err} run(s) failed because Gemini was unavailable and are excluded. Re-run later for a full result.")
    print(f"Questions: {len(ans)} answerable, {len(una)} unanswerable  (top-k={args.k}, threshold EN={rag.MIN_SIMILARITY}, TA={rag.MIN_SIMILARITY_TAMIL})")
    if len(ans):
        print(f"Retrieval hit rate : {ans['retrieval_hit'].mean():.0%}")
        print(f"False refusal rate : {ans['refused'].mean():.0%}  (answerable questions wrongly refused)")
        if not args.retrieval_only:
            scored = ans[ans["correct"].notna()]
            correct = (scored["correct"] == True).sum()  # noqa: E712
            print(f"Answer correctness : {correct}/{len(ans)} = {correct / len(ans):.0%}  (refusals count as wrong)")
    if len(una):
        print(f"Refusal accuracy   : {una['refused'].mean():.0%}  (unanswerable questions correctly refused)")

    out_file = f"results_{args.label}.csv"
    res_df.to_csv(out_file, index=False, encoding="utf-8-sig")
    print(f"\nDetails saved to {out_file}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval_questions.csv")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--k", type=int, default=rag.TOP_K)
    ap.add_argument("--page-tol", type=int, default=1, help="allowed page difference for a retrieval hit")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--delay", type=float, default=6.0, help="seconds between Gemini calls")
    ap.add_argument("--repeat", type=int, default=1,
                    help="run each question N times in full mode (Gemini answers vary between runs)")
    ap.add_argument("--no-translate", action="store_true",
                    help="search Tamil questions as-is (no English translation) to compare")
    _args = ap.parse_args()
    if _args.no_translate:
        rag.TRANSLATE_TAMIL = False
    main(_args)