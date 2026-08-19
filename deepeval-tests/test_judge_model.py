import asyncio

from pydantic import BaseModel

from conftest import OllamaJudgeModel, judge_model, json_schema_metric


class FakeResponse:
    def __init__(self, content: str):
        self._content = content

    def raise_for_status(self):
        return None

    def json(self):
        return {"message": {"content": self._content}}


class ScoreSchema(BaseModel):
    score: int


def test_generate_posts_to_ollama_chat(monkeypatch):
    calls = {}

    def fake_post(url, headers, json, timeout):
        calls["url"] = url
        calls["headers"] = headers
        calls["json"] = json
        calls["timeout"] = timeout
        return FakeResponse("judge output")

    monkeypatch.setattr("conftest.requests.post", fake_post)

    model = OllamaJudgeModel(
        model="judge-model",
        base_url="https://ollama.example",
        api_key="test-key",
        temperature=0.25,
    )

    content, cost = model.generate("score this")

    assert content == "judge output"
    assert cost == 0.0
    assert calls["url"] == "https://ollama.example/api/chat"
    assert calls["headers"]["Authorization"] == "Bearer test-key"
    assert calls["json"] == {
        "model": "judge-model",
        "messages": [{"role": "user", "content": "score this"}],
        "stream": False,
        "temperature": 0.25,
    }
    assert calls["timeout"] == 120


def test_generate_with_schema_parses_markdown_wrapped_json(monkeypatch):
    monkeypatch.setattr(
        "conftest.requests.post",
        lambda *args, **kwargs: FakeResponse("```json\n{\"score\": 1}\n```"),
    )

    model = OllamaJudgeModel(model="judge-model", base_url="https://ollama.example")
    result, cost = model.generate("score this", schema=ScoreSchema)

    assert result == ScoreSchema(score=1)
    assert cost == 0.0


def test_async_generate_uses_same_request_path(monkeypatch):
    monkeypatch.setattr(
        "conftest.requests.post",
        lambda *args, **kwargs: FakeResponse("judge output"),
    )

    model = OllamaJudgeModel(model="judge-model", base_url="https://ollama.example")
    content, cost = asyncio.run(model.a_generate("score this"))

    assert content == "judge output"
    assert cost == 0.0


def test_json_schema_metric_uses_custom_judge_model():
    metric = json_schema_metric("must be valid JSON")
    assert metric.model is judge_model
