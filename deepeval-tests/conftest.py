"""
Shared fixtures and configuration for deepeval LLM evaluation tests.
"""

import asyncio
import json
import os
import re

import requests
from deepeval.metrics import GEval
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCaseParams


DEFAULT_JUDGE_MODEL = os.getenv("DEEPEVAL_JUDGE_MODEL", "mistral-large-3:675b")
DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "https://ollama.com")
DEFAULT_OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "")
DEFAULT_TEMPERATURE = float(os.getenv("DEEPEVAL_JUDGE_TEMPERATURE", "0"))
TIMEOUT = 120


class OllamaJudgeModel(DeepEvalBaseLLM):
    """DeepEval judge model backed by the same Ollama API used by the app."""

    def __init__(
        self,
        model: str = DEFAULT_JUDGE_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        api_key: str = DEFAULT_OLLAMA_API_KEY,
        temperature: float = DEFAULT_TEMPERATURE,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        super().__init__(model)

    def load_model(self):
        return self

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _load_json(content: str) -> dict:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
        return json.loads(cleaned)

    def _generate(self, prompt: str, schema=None):
        response = requests.post(
            f"{self.base_url}/api/chat",
            headers=self._headers(),
            json={
                "model": self.name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "temperature": self.temperature,
            },
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]

        if schema is None:
            return content

        data = self._load_json(content)
        if hasattr(schema, "model_validate"):
            return schema.model_validate(data)
        return schema.parse_obj(data)

    def generate(self, prompt: str, schema=None):
        return self._generate(prompt, schema=schema), 0.0

    async def a_generate(self, prompt: str, schema=None):
        return await asyncio.to_thread(self.generate, prompt, schema)

    def get_model_name(self):
        return f"{self.name} (Ollama Judge)"


judge_model = OllamaJudgeModel()


# ---------------------------------------------------------------------------
# Reusable GEval metric factories
# ---------------------------------------------------------------------------

def json_schema_metric(schema_description: str):
    """Creates a GEval metric that checks JSON schema compliance."""
    return GEval(
        name="JSON Schema Compliance",
        criteria=(
            "Evaluate whether the actual output is valid JSON that conforms to "
            "the required schema. Only check structure, key names, and data "
            "types — do NOT penalize for specific values. "
            + schema_description
        ),
        evaluation_params=[
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        model=judge_model,
        threshold=0.5,
    )


def output_correctness_metric():
    """Creates a GEval metric that checks factual/logical correctness."""
    return GEval(
        name="Output Correctness",
        criteria=(
            "Determine whether the actual output is logically correct and "
            "reasonable given the input text. The analysis should make sense "
            "for the provided input."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        model=judge_model,
        threshold=0.5,
    )


def answer_relevancy_metric():
    """Creates a GEval metric that checks whether the output is topically
    relevant to the input.  Unlike AnswerRelevancyMetric (which assumes a
    Q&A format), this works for classification and analysis endpoints where
    the output is structured metadata about the input text."""
    return GEval(
        name="Answer Relevancy",
        criteria=(
            "Evaluate whether the actual output is topically relevant to the "
            "input text. The labels, categories, or analysis in the output "
            "should directly relate to the subject matter of the input. "
            "Structured metadata (labels, categories, confidence scores) that "
            "accurately describes the input text should be considered relevant."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        model=judge_model,
        threshold=0.5,
    )
