"""Gemini agent loop with a fake client (no network): step-limit fallback and answer language."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from google.genai import types  # noqa: E402

from opsagent.agent import GeminiAgent, detect_language  # noqa: E402

USAGE = SimpleNamespace(prompt_token_count=10, candidates_token_count=5)


class FakeModels:
    """Always asks for another tool call while tools are allowed; answers when tools are disabled."""
    def __init__(self):
        self.configs = []

    def generate_content(self, model, contents, config):
        self.configs.append(config)
        if config.tool_config.function_calling_config.mode == "NONE":
            return SimpleNamespace(function_calls=None, text="Final answer from evidence.", usage_metadata=USAGE)
        call = types.FunctionCall(name="list_kpis", args={})
        content = types.Content(role="model", parts=[types.Part(function_call=call)])
        return SimpleNamespace(function_calls=[call], candidates=[SimpleNamespace(content=content)],
                               text=None, usage_metadata=USAGE)


def make_agent(max_steps=3):
    a = object.__new__(GeminiAgent)
    a.types, a.model, a.max_steps = types, "fake", max_steps
    a.tools = [types.Tool(function_declarations=[types.FunctionDeclaration(name="list_kpis", description="x")])]
    a.client = SimpleNamespace(models=FakeModels())
    return a


def test_step_limit_ends_with_an_answer_not_an_error_message():
    a = make_agent(max_steps=3)
    r = a.run("Why did ticket volume jump in late October?")
    assert r.answer == "Final answer from evidence." and r.hit_step_limit
    assert len(r.steps) == 3 and r.input_tokens == 40


def test_answer_language_is_set_from_the_question():
    a = make_agent(max_steps=1)
    a.run("退款率為什麼在十月上升？")
    assert "Traditional Chinese" in a.client.models.configs[0].system_instruction
    a = make_agent(max_steps=1)
    a.run("Why did the refund rate increase in October?")
    assert "in English." in a.client.models.configs[0].system_instruction


def test_detect_language():
    assert detect_language("Kenapa refund naik bulan Oktober?") == "id"
    assert detect_language("En octubre de 2026, la tasa de reembolsos aumentó") == "other"
