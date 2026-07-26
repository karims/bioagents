import pytest

from bioagents.core.registry import get_agent, get_agents
from bioagents.core.skills import get_skill_description
from bioagents.core.task import Task
from bioagents.llm.prompts import build_bug_prompt
from bioagents.llm.provider import (
    MockProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderStructuredOutputError,
    get_provider_from_env,
    provider_from_env,
)


def test_provider_from_env_returns_none_without_configuration(monkeypatch) -> None:
    monkeypatch.delenv("BIOAGENTS_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("BIOAGENTS_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("BIOAGENTS_LLM_API_KEY", raising=False)
    monkeypatch.delenv("BIOAGENTS_LLM_MODEL", raising=False)
    monkeypatch.delenv("BIOAGENTS_OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("BIOAGENTS_OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("BIOAGENTS_OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("BIOAGENTS_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("BIOAGENTS_OPENAI_MODEL", raising=False)

    assert provider_from_env() is None


def test_get_provider_from_env_selects_ollama(monkeypatch) -> None:
    monkeypatch.setenv("BIOAGENTS_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("BIOAGENTS_OLLAMA_MODEL", "llama3.1:8b")
    monkeypatch.delenv("BIOAGENTS_OLLAMA_BASE_URL", raising=False)

    mode, provider = get_provider_from_env()

    assert mode == "ollama"
    assert isinstance(provider, OllamaProvider)
    assert provider.base_url == "http://localhost:11434"


def test_invalid_ollama_config_falls_back_cleanly(monkeypatch) -> None:
    monkeypatch.setenv("BIOAGENTS_LLM_PROVIDER", "ollama")
    monkeypatch.delenv("BIOAGENTS_OLLAMA_MODEL", raising=False)

    mode, provider = get_provider_from_env()

    assert mode == "fallback"
    assert provider is None


def test_openai_compatible_mode_selected_when_configured(monkeypatch) -> None:
    monkeypatch.setenv("BIOAGENTS_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("BIOAGENTS_OPENAI_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("BIOAGENTS_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("BIOAGENTS_OPENAI_MODEL", "test-model")

    mode, provider = get_provider_from_env()

    assert mode == "openai"
    assert provider is not None


def test_legacy_env_vars_still_work(monkeypatch) -> None:
    monkeypatch.delenv("BIOAGENTS_LLM_PROVIDER", raising=False)
    monkeypatch.setenv("BIOAGENTS_LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("BIOAGENTS_LLM_API_KEY", "test-key")
    monkeypatch.setenv("BIOAGENTS_LLM_MODEL", "test-model")

    mode, provider = get_provider_from_env()

    assert mode == "openai"
    assert provider is not None


def test_openai_structured_generation_passes_json_schema(monkeypatch) -> None:
    captured = {}

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"choices":[{"message":{"content":"{\\"ok\\": true}"}}]}'

    def fake_urlopen(req, timeout):
        captured["body"] = req.data.decode("utf-8")
        captured["timeout"] = timeout
        return _Response()

    monkeypatch.setattr("bioagents.llm.provider.request.urlopen", fake_urlopen)
    provider = OpenAICompatibleProvider(
        base_url="https://api.example.com/v1",
        api_key="secret",
        model="model",
    )

    result = provider.generate_structured(
        "prompt",
        {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
        "travel_plan",
    )

    body = captured["body"]
    assert '"response_format"' in body
    assert '"type": "json_schema"' in body
    assert '"strict": true' in body
    assert result.parsed == {"ok": True}
    assert result.structured_output_used is True
    assert result.generation_mode == "native_structured"
    assert result.provider_debug["api_mode"] == "chat_completions"


def test_openai_structured_generation_falls_back_to_json_mode_only_when_unsupported(monkeypatch) -> None:
    calls = []

    class _Unsupported(Exception):
        status_code = 400

        def __str__(self):
            return "model does not support response_format json_schema"

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"choices":[{"message":{"content":"{\\"ok\\": true}"}}]}'

    def fake_urlopen(req, timeout):
        calls.append(req.data.decode("utf-8"))
        if len(calls) == 1:
            raise _Unsupported()
        return _Response()

    monkeypatch.setattr("bioagents.llm.provider.request.urlopen", fake_urlopen)
    provider = OpenAICompatibleProvider(
        base_url="https://api.example.com/v1",
        api_key="secret",
        model="old-model",
    )

    result = provider.generate_structured(
        "prompt",
        {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
        "travel_plan",
    )

    assert len(calls) == 2
    assert '"type": "json_schema"' in calls[0]
    assert '"type": "json_object"' in calls[1]
    assert result.parsed == {"ok": True}
    assert result.structured_output_used is False
    assert result.generation_mode == "json_mode"
    assert result.provider_debug["native_structured_failure"]["generation_mode"] == "native_structured"


def test_openai_auth_error_does_not_trigger_json_mode_fallback(monkeypatch) -> None:
    calls = []

    class _AuthError(Exception):
        status_code = 401

        def __str__(self):
            return "invalid API key sk-test"

    def fake_urlopen(req, timeout):
        calls.append(req.data.decode("utf-8"))
        raise _AuthError()

    monkeypatch.setattr("bioagents.llm.provider.request.urlopen", fake_urlopen)
    provider = OpenAICompatibleProvider(
        base_url="https://api.example.com/v1",
        api_key="secret",
        model="model",
    )

    try:
        provider.generate_structured(
            "prompt",
            {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
            "travel_plan",
        )
    except ProviderStructuredOutputError as exc:
        assert exc.category == "provider_auth_error"
        assert "sk-test" not in exc.debug["sanitized_message"]
    else:
        raise AssertionError("expected provider auth error")

    assert len(calls) == 1


def test_malformed_openai_response_is_response_extraction_error(monkeypatch) -> None:
    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"not_choices":[]}'

    monkeypatch.setattr("bioagents.llm.provider.request.urlopen", lambda req, timeout: _Response())
    provider = OpenAICompatibleProvider(
        base_url="https://api.example.com/v1",
        api_key="secret",
        model="model",
    )

    with pytest.raises(ProviderStructuredOutputError) as exc:
        provider.generate_structured(
            "prompt",
            {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
            "travel_plan",
        )

    assert exc.value.category == "response_extraction_error"


def test_demo_agents_fallback_when_provider_is_unavailable() -> None:
    agents = get_agents(None, provider=None)
    submissions = agents[0].act(Task(task_type="pr_review", data="x"), _EmptyBoard())

    assert submissions[0].hypothesis.text == "possible bug"


def test_demo_agents_use_provider_when_available() -> None:
    agents = get_agents(None, provider=MockProvider("unsafe attribute access"))
    submissions = agents[0].act(Task(task_type="pr_review", data="x"), _EmptyBoard())

    assert submissions[0].hypothesis.text == "unsafe attribute access"


def test_provider_failure_sets_warning_and_falls_back_cleanly() -> None:
    agents = get_agents(None, provider=_FailingProvider())

    submissions = agents[0].act(Task(task_type="pr_review", data="x"), _EmptyBoard())

    assert agents[0].last_provider_warning == "provider_warning=ollama generation failed; using fallback"
    assert submissions[0].hypothesis.text == "possible bug"


def test_prompts_request_short_plain_output() -> None:
    bug_agent = get_agent("bug_agent", provider=None)
    prompt = build_bug_prompt(
        Task(task_type="pr_review", data="x"),
        _EmptyBoard(),
        bug_agent.skills,
        [get_skill_description(skill) for skill in bug_agent.skills],
    )

    assert "exactly one short plain sentence" in prompt
    assert "No markdown, bullets, code, explanation, or quotes." in prompt


def test_agent_cleans_generated_text() -> None:
    agents = get_agents(None, provider=MockProvider('"Unsafe access."\nExtra detail'))

    submissions = agents[0].act(Task(task_type="pr_review", data="x"), _EmptyBoard())

    assert submissions[0].hypothesis.text == "Unsafe access."


class _EmptyBoard:
    def get_all(self) -> list[object]:
        return []


class _FailingProvider:
    mode_name = "ollama"

    def generate(self, prompt: str) -> str:
        raise RuntimeError("boom")
