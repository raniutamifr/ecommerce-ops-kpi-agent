"""Evaluate the agent against the injected incidents (ground truth in data/generate_data.py).

Checks per question:
  kpi        the agent analysed the right KPI (explain_change was called for it)
  window     the analysed window overlaps the true incident dates
  driver     the answer names the true driver (e.g. the carrier or seller)
  grounded   every percentage in the answer matches a number returned by a tool (no invented numbers)
  language   the answer is written in the language of the question

    python eval/run_eval.py --provider mock
    python eval/run_eval.py --provider gemini
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "data"))
from generate_data import INCIDENTS  # noqa: E402
from opsagent import config  # noqa: E402
from opsagent.agent import detect_language, make_agent  # noqa: E402

config.load_env()  # .env overrides empty shell variables

INC = {i["id"]: i for i in INCIDENTS}


def numbers(obj, out=None):
    out = set() if out is None else out
    if isinstance(obj, dict):
        for v in obj.values(): numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj: numbers(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.update({float(obj), 100 * float(obj)})
    return out


def grounded(answer, steps, tol=0.06):
    pool = set()
    for s in steps: numbers(s.result, pool)
    # accept both decimal separators: "12.49%" (English) and "12,49%" (Indonesian)
    vals = [float(x.replace(",", ".")) for x in re.findall(r"(-?\d+(?:[.,]\d+)?)\s*%", answer)]
    bad = [v for v in vals if not any(abs(v - p) <= tol * max(1, abs(p)) or abs(v - p) < 0.6 for p in pool)]
    return not bad, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["gemini", "mock"], default=None)
    ap.add_argument("--out", default=str(ROOT / "eval" / "results.json"))
    a = ap.parse_args()
    agent = make_agent(a.provider)
    qs = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    rows = []
    for q in qs:
        t0 = time.time()
        r = agent.run(q["question"])
        inc = INC[q["incident"]]
        ex = [s for s in r.steps if s.tool == "explain_change"]
        kpi_ok = any(s.args.get("kpi") == q["kpi"] for s in ex)
        win_ok = any(s.args.get("start", "9") <= inc["end"] and s.args.get("end", "0") >= inc["start"] for s in ex)
        drv_ok = any(x.lower() in r.answer.lower() for x in q["expect_any"])
        g_ok, bad = grounded(r.answer, r.steps)
        lang_ok = detect_language(r.answer) == detect_language(q["question"])
        rows.append({"id": q["id"], "question": q["question"], "kpi": kpi_ok, "window": win_ok, "driver": drv_ok,
                     "grounded": g_ok, "language": lang_ok, "ungrounded_numbers": bad,
                     "hit_step_limit": getattr(r, "hit_step_limit", False), "tool_calls": len(r.steps),
                     "tokens": r.input_tokens + r.output_tokens,
                     "steps": [{"tool": st.tool, "args": st.args, "result": st.result} for st in r.steps], "seconds": round(time.time() - t0, 1),
                     "provider": f"{r.provider}/{r.model}", "answer": r.answer})
        print(f"{q['id']}  kpi={kpi_ok!s:5} window={win_ok!s:5} driver={drv_ok!s:5} grounded={g_ok!s:5} "
              f"language={lang_ok!s:5} calls={len(r.steps)} {rows[-1]['seconds']}s")
    n = len(rows)
    summary = {k: f"{sum(r[k] for r in rows)}/{n}" for k in ("kpi", "window", "driver", "grounded", "language")}
    print("summary:", summary)
    Path(a.out).write_text(json.dumps({"summary": summary, "results": rows}, indent=1, ensure_ascii=False, default=str),
                           encoding="utf-8")


if __name__ == "__main__":
    main()
