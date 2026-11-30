"""Tool-using agent for operations KPI questions.

Two back-ends share the same tools and the same trace format:
  * gemini : Google Gemini with function calling (set GEMINI_API_KEY)
  * mock   : a deterministic planner that calls the same tools, so the project runs without an API key

    python -m opsagent.agent "Why did late deliveries go up in September?"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field

import pandas as pd

from . import config, kpis, tools

SYSTEM_PROMPT = """You are an operations analyst for an e-commerce marketplace.
You answer questions about operational KPIs (late deliveries, refunds, customer-service tickets, payment failures)
using ONLY the tools provided. Data cover orders from 2026-08-03 to 2026-11-15.

Working method:
1. If the question is about a change or a problem, call find_anomalies to locate when it happened.
2. Call explain_change for that window to find the segments that drive the change.
3. Use run_sql only for details the other tools do not give (e.g. a list of affected orders or sellers).
4. Answer in the language of the question with: what changed (numbers, dates), the main driver(s) with their
   share of the change, the evidence, and 2-3 concrete next actions for the operations team.
Never invent numbers; every number must come from a tool result. If the data cannot answer, say so."""

FINAL_TURN = ("Tool budget reached. Do not call more tools. Write the final answer now from the tool results above, "
              "in the required format, and say which points could not be verified.")

_ID_WORDS = set("yang dan di ke dari untuk pada ini itu dengan kenapa mengapa naik turun bulan berapa apa tidak".split())
_EN_WORDS = set("the and of to is was in for with why what did does how rate from by on".split())
LANG_NAMES = {"zh": "Traditional Chinese", "id": "Bahasa Indonesia", "en": "English"}


def detect_language(text: str) -> str:
    """'zh', 'id', 'en' or 'other'. Small heuristic for the three languages the app supports."""
    letters = re.findall(r"[^\W\d_]", text)
    if letters and sum("\u4e00" <= ch <= "\u9fff" for ch in letters) / len(letters) > 0.2:
        return "zh"
    words = re.findall(r"[a-z]+", text.lower())
    n_id, n_en = sum(w in _ID_WORDS for w in words), sum(w in _EN_WORDS for w in words)
    if max(n_id, n_en) == 0 or max(n_id, n_en) < 0.03 * len(words):
        return "other"
    return "id" if n_id > n_en else "en"


@dataclass
class Step:
    tool: str
    args: dict
    result: object


@dataclass
class AgentResult:
    question: str
    answer: str
    steps: list[Step] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    hit_step_limit: bool = False

    def trace(self) -> str:
        lines = [f"[{self.provider}/{self.model}] {self.question}"]
        for i, s in enumerate(self.steps, 1):
            lines.append(f"  {i}. {s.tool}({json.dumps(s.args, default=str)}) -> {tools.short(s.result, 160)}")
        lines.append(f"  tokens: {self.input_tokens} in / {self.output_tokens} out")
        return "\n".join(lines)


# --------------------------------------------------------------------------- Gemini
class GeminiAgent:
    def __init__(self, model: str | None = None, max_steps: int = 8):
        from google import genai
        from google.genai import types
        key = config.gemini_key()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (run scripts/set_gemini_key.sh) - or use --provider mock")
        self.types = types
        self.client = genai.Client(api_key=key)
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.max_steps = max_steps
        decls = [types.FunctionDeclaration(name=n, description=t["description"], parameters_json_schema=t["parameters"])
                 for n, t in tools.TOOLS.items()]
        self.tools = [types.Tool(function_declarations=decls)]

    def _config(self, language: str, allow_tools: bool = True):
        """The answer language is set explicitly: "answer in the language of the question" alone once produced
        a Spanish answer to an English question (eval Q3)."""
        T = self.types
        mode = "AUTO" if allow_tools else "NONE"
        return T.GenerateContentConfig(
            system_instruction=f"{SYSTEM_PROMPT}\nWrite the final answer in {LANG_NAMES.get(language, 'English')}.",
            temperature=0.1, tools=self.tools,
            tool_config=T.ToolConfig(function_calling_config=T.FunctionCallingConfig(mode=mode)),
            automatic_function_calling=T.AutomaticFunctionCallingConfig(disable=True))

    def _generate(self, contents, config, retries: int = 4):
        """generate_content with exponential back-off on rate limits (429) and transient server errors (5xx)."""
        from google.genai import errors
        for attempt in range(retries + 1):
            try:
                return self.client.models.generate_content(model=self.model, contents=contents, config=config)
            except errors.APIError as e:
                if getattr(e, "code", None) not in (429, 500, 502, 503, 504) or attempt == retries:
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))

    def _count(self, res: AgentResult, r) -> None:
        u = r.usage_metadata
        res.input_tokens += (u.prompt_token_count or 0) if u else 0
        res.output_tokens += (u.candidates_token_count or 0) if u else 0

    def run(self, question: str) -> AgentResult:
        T = self.types
        res = AgentResult(question, "", provider="gemini", model=self.model)
        lang = detect_language(question)
        cfg = self._config(lang)
        contents = [T.Content(role="user", parts=[T.Part.from_text(text=question)])]
        for _ in range(self.max_steps):
            r = self._generate(contents, cfg)
            self._count(res, r)
            calls = r.function_calls or []
            if not calls:
                res.answer = r.text or ""
                return res
            contents.append(r.candidates[0].content)  # keep the model turn (incl. thought signatures)
            parts = []
            for c in calls:
                out = tools.call(c.name, dict(c.args or {}))
                res.steps.append(Step(c.name, dict(c.args or {}), out))
                parts.append(T.Part.from_function_response(name=c.name, response={"result": json.loads(json.dumps(out, default=str))}))
            contents.append(T.Content(role="user", parts=parts))
        # step budget used up (eval Q6): one last turn with tools disabled, so the user still gets an answer
        contents.append(T.Content(role="user", parts=[T.Part.from_text(text=FINAL_TURN)]))
        r = self._generate(contents, self._config(lang, allow_tools=False))
        self._count(res, r)
        res.answer = r.text or "Stopped after the maximum number of tool calls."
        res.hit_step_limit = True
        return res


# --------------------------------------------------------------------------- mock (no API key)
KEYWORDS = [  # checked in this order: the most specific KPI first
    ("payment_ticket_rate", r"payment|card|gateway|pembayaran|付款|支付"),
    ("ticket_rate", r"ticket|customer.service|\bcs\b|complain|keluhan|客服"),
    ("refund_rate", r"refund|return|retur|退款|退貨"),
    ("late_delivery_rate", r"late deliver|delay|deliver|shipping|terlambat|pengiriman|延遲|配送|物流"),
]
ACTIONS = {
    "late_delivery_rate": ["Escalate to the carrier account manager with the affected lane and dates.",
                           "Temporarily shift volume of the affected lane to the best-performing carrier.",
                           "Send proactive delay notices to affected buyers to reduce 'where is my order' tickets."],
    "refund_rate": ["Review the listings of the driving seller against the product received (spec mismatch).",
                    "Hold or warn the seller and require listing correction before new sales.",
                    "Add a refund-rate alert per seller (e.g. > 3x category baseline for 7 days)."],
    "payment_ticket_rate": ["Check the payment-gateway status and error logs for the affected method and dates.",
                            "Show buyers an alternative payment method while the gateway is degraded.",
                            "Prepare a CS macro for payment-failure tickets to keep response time low."],
    "ticket_rate": ["Identify the ticket topic that grew and route it to a dedicated queue.",
                    "Fix the upstream cause (see driver) and publish a status banner to deflect tickets.",
                    "Track first-response time for the affected topic until volume normalises."],
}


def _window(anoms: pd.DataFrame | list, kpi: str) -> tuple[str, str]:
    """Consecutive anomalous weeks around the strongest one -> [start, end]."""
    weeks = sorted({a["week_start"] for a in anoms if a["kpi"] == kpi})
    top = max((a for a in anoms if a["kpi"] == kpi), key=lambda a: a["z_score"])["week_start"]
    i = weeks.index(top)
    lo = hi = i
    while lo > 0 and (pd.Timestamp(weeks[lo]) - pd.Timestamp(weeks[lo - 1])).days == 7: lo -= 1
    while hi < len(weeks) - 1 and (pd.Timestamp(weeks[hi + 1]) - pd.Timestamp(weeks[hi])).days == 7: hi += 1
    end = min(pd.Timestamp(weeks[hi]) + pd.Timedelta(days=6), kpis.order_frame().order_date.max())
    return weeks[lo], end.strftime("%Y-%m-%d")


def _fmt_seg(seg: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in seg.items())


class MockAgent:
    """Rule-based planner: picks the KPI from keywords, then find_anomalies -> explain_change -> templated answer."""
    model = "rule-based"

    def run(self, question: str) -> AgentResult:
        res = AgentResult(question, "", provider="mock", model=self.model)
        q = question.lower()
        kpi = next((k for k, pat in KEYWORDS if re.search(pat, q)), None)
        args = {"kpi": kpi} if kpi else {}
        anoms = tools.call("find_anomalies", args)
        res.steps.append(Step("find_anomalies", args, anoms))
        if not anoms:
            res.answer = "No significant increase was found for this KPI in the data period."
            return res
        kpi = kpi or anoms[0]["kpi"]
        start, end = _window(anoms, kpi)
        a2 = {"kpi": kpi, "start": start, "end": end}
        rc = tools.call("explain_change", a2)
        res.steps.append(Step("explain_change", a2, rc))
        top = rc["top_segments"][0]
        label = kpis.KPIS[kpi]["label"]
        lines = [f"**{label}** rose from {rc['rate_baseline']:.1%} to {rc['rate_incident']:.1%} "
                 f"(+{rc['change_pp']:.2f} pp) between {start} and {end}, compared with the previous 4 weeks.",
                 "",
                 f"**Main driver:** {_fmt_seg(top['segment'])} - its rate went from {top['rate_baseline']:.1%} to "
                 f"{top['rate_incident']:.1%} on {top['n_orders']:,} orders, which accounts for about "
                 f"{min(rc['explained_share_by_top_segment'], 1.0):.0%} of the increase."]
        others = [s for s in rc["top_segments"][1:3]]
        if others:
            lines.append("Other large contributors (overlapping): " + "; ".join(
                f"{_fmt_seg(s['segment'])} ({s['contribution_pp']:+.2f} pp)" for s in others))
        for k, v in rc.items():
            if k.startswith("change_by_"):
                top_r = max(v, key=v.get)
                lines.append(f"By {k[10:-3].replace('_', ' ')}: '{top_r}' grew most ({v[top_r]:+.2f} pp of orders).")
        lines += ["", "**Next actions:**"] + [f"{i}. {a}" for i, a in enumerate(ACTIONS[kpi], 1)]
        res.answer = "\n".join(lines)
        return res


def make_agent(provider: str | None = None):
    p = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower() or ("gemini" if config.gemini_key() else "mock")
    return GeminiAgent() if p == "gemini" else MockAgent()


def main():
    config.load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--provider", choices=["gemini", "mock"])
    a = ap.parse_args()
    r = make_agent(a.provider).run(a.question)
    print(r.trace(), "\n")
    print(r.answer)


if __name__ == "__main__":
    main()
