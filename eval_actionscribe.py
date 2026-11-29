"""
ActionScribe eval.
Put this file in the REPO ROOT (next to sample_meeting.mp3) and run from there:

    python eval_actionscribe.py

Needs GROQ_API_KEY in .env (Notion/Slack keys are NOT needed: dispatch step is skipped).
Measures:
  A) Whisper transcription: time + word error rate (WER) on sample_meeting.mp3
  B) Extraction benchmark: 5 hand-written transcripts with known ground truth
     -> item recall, owner accuracy, deadline accuracy, extra (false-positive) items
  C) Per-stage latency (extractor / prioritizer / formatter) + end-to-end
  D) Output consistency: priority_score == urgency_score x impact_score
"""
import json
import os
import re
import statistics
import sys
import time

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.extractor_agent import run_extractor
from agents.formatter_agent import run_formatter
from agents.prioritizer_agent import run_prioritizer
from transcriber.whisper_api import WhisperTranscriber

AUDIO_FILE = "sample_meeting.mp3"
AUDIO_TEXT = (
    "Hi everyone, let's quickly align on our sprint tasks. "
    "Shubham, you need to complete the payment module API integration by July 25th, 2026. "
    "Vijay, please verify all unit tests pass before the QA handoff on July 28th. "
    "Priya will configure the staging server environment by EOD tomorrow. "
    "Let's make sure our Notion database and Slack channel are updated correctly. Thanks team!"
)

# Each expected item: (owner, [keywords, any one must appear in task], expected ISO deadline or None)
BENCH = [
    {
        "name": "sprint-sync (audio text)",
        "text": AUDIO_TEXT,
        "expected": [
            ("Shubham", ["payment", "api"], "2026-07-25"),
            ("Vijay", ["test", "qa"], "2026-07-28"),
            ("Priya", ["staging"], None),
        ],
    },
    {
        "name": "sprint-planning",
        "text": (
            "Okay team, quick planning. Rahul will finalize the login redesign mockups by December 4th, 2026. "
            "Anita, please fix the checkout bug before the December 6th, 2026 release. "
            "Karan will update the API documentation by December 10th, 2026. "
            "We also talked about the office party but nothing needs to be decided."
        ),
        "expected": [
            ("Rahul", ["mockup", "login", "redesign"], "2026-12-04"),
            ("Anita", ["checkout", "bug"], "2026-12-06"),
            ("Karan", ["documentation", "docs", "api"], "2026-12-10"),
        ],
    },
    {
        "name": "client-call",
        "text": (
            "Thanks for joining the client call recap. Neha will send the revised pricing proposal to the client "
            "by January 12th, 2027. Amit will schedule a follow-up demo with the client sometime next month. "
            "Sara needs to review the contract with the legal team by January 15th, 2027."
        ),
        "expected": [
            ("Neha", ["pricing", "proposal"], "2027-01-12"),
            ("Amit", ["demo"], None),
            ("Sara", ["contract"], "2027-01-15"),
        ],
    },
    {
        "name": "eng-retro",
        "text": (
            "From the retro: Dev will set up the CI pipeline for the mobile app by November 30th, 2026. "
            "Pooja is going to migrate the database to the new cluster by December 15th, 2026. "
            "Someone should also look into the memory leak in the worker service, but nobody volunteered."
        ),
        "expected": [
            ("Dev", ["ci", "pipeline"], "2026-11-30"),
            ("Pooja", ["database", "migrate"], "2026-12-15"),
            ("TBD", ["memory", "leak"], None),
        ],
    },
    {
        "name": "no-action-discussion",
        "text": (
            "We reviewed last quarter's metrics. Traffic was up and churn was flat. The team felt the roadmap "
            "is on track. We had a general discussion about hiring but made no decisions and no commitments."
        ),
        "expected": [],
    },
]


# ---------- helpers ----------
def norm_words(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def wer(ref, hyp):
    r, h = norm_words(ref), norm_words(hyp)
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return d[len(r)][len(h)] / max(len(r), 1)


def get(item, key, default=""):
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def to_dict(item):
    if isinstance(item, dict):
        return item
    return item.model_dump() if hasattr(item, "model_dump") else item.__dict__


def with_retry(fn, *a):
    for attempt in range(3):
        try:
            return fn(*a)
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                wait = 20 * (attempt + 1)
                print(f"  rate limit, waiting {wait}s...")
                time.sleep(wait)
                continue
            raise
    return fn(*a)


# ---------- Part A ----------
def part_a():
    print("\n=== A) Transcription ===")
    if not os.path.exists(AUDIO_FILE):
        print(f"{AUDIO_FILE} not found in this folder, skipping.")
        return None
    t = WhisperTranscriber()
    with open(AUDIO_FILE, "rb") as f:
        t0 = time.time()
        text = with_retry(t.transcribe, f, AUDIO_FILE)
        secs = time.time() - t0
    w = wer(AUDIO_TEXT, text)
    print(f"Transcription time: {secs:.2f}s | WER: {w*100:.1f}%")
    print(f"Transcript: {text[:200]}")
    return {"seconds": secs, "wer": w, "text": text}


# ---------- Part B/C/D ----------
def run_pipeline(text):
    timing = {}
    t0 = time.time()
    raw = with_retry(run_extractor, text)
    timing["extractor"] = time.time() - t0
    if not raw:
        return [], timing
    t1 = time.time()
    pri = with_retry(run_prioritizer, raw)
    timing["prioritizer"] = time.time() - t1
    t2 = time.time()
    fin = with_retry(run_formatter, pri)
    timing["formatter"] = time.time() - t2
    timing["total"] = time.time() - t0
    return [to_dict(i) for i in fin], timing


def part_b():
    print("\n=== B/C/D) Extraction benchmark ===")
    total_expected = matched = owner_ok = 0
    deadline_expected = deadline_ok = 0
    extras = 0
    no_action_items = None
    score_ok = score_total = 0
    stage = {"extractor": [], "prioritizer": [], "formatter": [], "total": []}
    detail = []

    for case in BENCH:
        print(f"\n[{case['name']}]")
        items, timing = run_pipeline(case["text"])
        for k, v in timing.items():
            stage.setdefault(k, []).append(v)
        print(f"  items extracted: {len(items)} | total {timing.get('total', timing.get('extractor', 0)):.2f}s")
        used = set()
        for owner, kws, dl in case["expected"]:
            total_expected += 1
            found = None
            for idx, it in enumerate(items):
                task = (str(get(it, "task", "")) + " " + str(get(it, "action", ""))).lower()
                if idx not in used and any(k in task for k in kws):
                    found = idx
                    break
            if found is None:
                print(f"  MISSED: {owner} / {kws}")
                continue
            used.add(found)
            matched += 1
            it = items[found]
            if owner.lower() in str(get(it, "owner", "")).lower():
                owner_ok += 1
            else:
                print(f"  owner mismatch: expected {owner}, got {get(it, 'owner')}")
            if dl:
                deadline_expected += 1
                if str(get(it, "deadline", "")) == dl:
                    deadline_ok += 1
                else:
                    print(f"  deadline mismatch: expected {dl}, got {get(it, 'deadline')}")
        extra = len(items) - len(used)
        extras += extra
        if not case["expected"]:
            no_action_items = len(items)
        for it in items:
            score_total += 1
            try:
                if int(get(it, "priority_score")) == int(get(it, "urgency_score")) * int(get(it, "impact_score")):
                    score_ok += 1
            except Exception:
                pass
        detail.append({"case": case["name"], "items": items, "timing": timing})
        time.sleep(3)

    return {
        "total_expected": total_expected, "matched": matched, "owner_ok": owner_ok,
        "deadline_expected": deadline_expected, "deadline_ok": deadline_ok,
        "extras": extras, "no_action_items": no_action_items,
        "score_ok": score_ok, "score_total": score_total, "stage": stage, "detail": detail,
    }


def main():
    a = part_a()
    b = part_b()
    print("\n=== SUMMARY ===")
    if a:
        print(f"Transcription: {a['seconds']:.2f}s for {AUDIO_FILE} | WER {a['wer']*100:.1f}%")
    print(f"Item recall:          {b['matched']}/{b['total_expected']}")
    print(f"Owner correct:        {b['owner_ok']}/{b['matched']} (of matched)")
    print(f"Explicit-date correct:{b['deadline_ok']}/{b['deadline_expected']}")
    print(f"Extra items (not in ground truth): {b['extras']}")
    print(f"Items extracted from no-action transcript: {b['no_action_items']} (ideal 0)")
    print(f"priority_score == urgency x impact: {b['score_ok']}/{b['score_total']}")
    for k in ("extractor", "prioritizer", "formatter", "total"):
        v = b["stage"].get(k, [])
        if v:
            print(f"{k:<12} median {statistics.median(v):.2f}s | max {max(v):.2f}s")
    with open("eval_actionscribe_results.json", "w") as f:
        json.dump({"transcription": a, "benchmark": b}, f, indent=2, default=str)
    print("Saved: eval_actionscribe_results.json")


if __name__ == "__main__":
    main()
