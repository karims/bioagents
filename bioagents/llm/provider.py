import json
import os
import re
from dataclasses import dataclass, field
from typing import Protocol
from urllib import error, request


@dataclass
class StructuredGenerationResult:
    parsed: dict | None
    raw_text: str | None
    mode: str
    provider_name: str
    structured_output_used: bool
    model: str | None = None
    failure_category: str | None = None
    sanitized_failure_detail: str | None = None
    provider_debug: dict | None = None
    generation_mode: str | None = None


class ProviderStructuredOutputError(Exception):
    def __init__(self, category: str, detail: str, debug: dict):
        super().__init__(detail)
        self.category = category
        self.detail = detail
        self.debug = debug


UNSUPPORTED_STRUCTURED_OUTPUT_CATEGORIES = {
    "unsupported_structured_output",
    "unsupported_model",
}


class Provider(Protocol):
    mode_name: str

    def generate(self, prompt: str) -> str:
        ...

    def generate_structured(
        self,
        prompt: str,
        schema: dict,
        schema_name: str,
    ) -> StructuredGenerationResult:
        ...


def _extract_json_object(text: str) -> dict | None:
    cleaned = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    if not (cleaned.startswith("{") and cleaned.endswith("}")):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


@dataclass
class OllamaProvider:
    model: str
    base_url: str = "http://localhost:11434"
    mode_name: str = field(default="ollama", init=False)

    def generate(self, prompt: str) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
            }
        ).encode("utf-8")
        req = request.Request(
            url=f"{self.base_url.rstrip('/')}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return str(payload.get("response", "")).strip()

    def generate_structured(
        self,
        prompt: str,
        schema: dict,
        schema_name: str,
    ) -> StructuredGenerationResult:
        raw = self.generate(
            f"{prompt}\n\nReturn JSON matching this schema exactly:\n{json.dumps(schema, indent=2)}"
        )
        return StructuredGenerationResult(
            parsed=_extract_json_object(raw),
            raw_text=raw,
            mode="json_prompt",
            provider_name=self.mode_name,
            structured_output_used=False,
            model=self.model,
            provider_debug=_provider_debug(
                provider=self.mode_name,
                model=self.model,
                api_mode="ollama_generate",
                generation_mode="text_json",
                structured_request_attempted=False,
                structured_output_used=False,
            ),
            generation_mode="text_json",
        )


@dataclass
class OpenAICompatibleProvider:
    base_url: str
    api_key: str
    model: str
    mode_name: str = field(default="openai-compatible", init=False)

    def generate(self, prompt: str) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = request.Request(
            url=f"{self.base_url.rstrip('/')}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with request.urlopen(req, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        choice = payload["choices"][0]
        message = choice.get("message", {})
        return str(message.get("content", "")).strip()

    def generate_structured(
        self,
        prompt: str,
        schema: dict,
        schema_name: str,
    ) -> StructuredGenerationResult:
        if "api.openai.com" in self.base_url:
            try:
                return self._generate_structured_with_openai_sdk(prompt, schema, schema_name)
            except ImportError as exc:
                raise ProviderStructuredOutputError(
                    "sdk_configuration_error",
                    "OpenAI SDK is not installed",
                    _provider_debug(
                        provider="openai",
                        model=self.model,
                        api_mode="chat_completions",
                        generation_mode="native_structured",
                        structured_request_attempted=True,
                        structured_output_used=False,
                        exception=exc,
                    ),
                ) from exc
            except ProviderStructuredOutputError as exc:
                if exc.category in UNSUPPORTED_STRUCTURED_OUTPUT_CATEGORIES:
                    return self._generate_json_mode_with_openai_sdk(prompt, schema, schema_name, exc.debug)
                raise
        try:
            return self._generate_structured_with_http(prompt, schema, schema_name)
        except ProviderStructuredOutputError as exc:
            if exc.category in UNSUPPORTED_STRUCTURED_OUTPUT_CATEGORIES:
                return self._generate_json_mode_with_http(prompt, schema, schema_name, exc.debug)
            raise

    def _generate_structured_with_http(
        self,
        prompt: str,
        schema: dict,
        schema_name: str,
    ) -> StructuredGenerationResult:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": _chat_completions_json_schema_format(schema, schema_name),
        }
        payload = self._post_chat_completions(body, "native_structured", True)
        return self._extract_chat_completion_payload(payload, True, "native_structured")

    def _generate_json_mode_with_http(
        self,
        prompt: str,
        schema: dict,
        schema_name: str,
        prior_debug: dict | None = None,
    ) -> StructuredGenerationResult:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": _json_mode_prompt(prompt, schema, schema_name)}],
            "response_format": {"type": "json_object"},
        }
        payload = self._post_chat_completions(body, "json_mode", False)
        result = self._extract_chat_completion_payload(payload, False, "json_mode")
        if prior_debug:
            result.provider_debug["native_structured_failure"] = prior_debug
        return result

    def _post_chat_completions(
        self,
        body: dict,
        generation_mode: str,
        structured_output_used: bool,
    ) -> dict:
        req = request.Request(
            url=f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise _provider_error_from_exception(
                exc,
                provider="openai",
                model=self.model,
                api_mode="chat_completions",
                generation_mode=generation_mode,
                structured_request_attempted=True,
                structured_output_used=structured_output_used,
            ) from exc

    def _extract_chat_completion_payload(
        self,
        payload: dict,
        structured_output_used: bool,
        generation_mode: str,
    ) -> StructuredGenerationResult:
        try:
            choices = payload.get("choices")
            if not isinstance(choices, list) or not choices:
                raise KeyError("choices")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise TypeError("choice must be an object")
            message = choice.get("message")
            if not isinstance(message, dict):
                raise KeyError("message")
        except (KeyError, TypeError) as exc:
            raise ProviderStructuredOutputError(
                "response_extraction_error",
                "could not extract chat completion message",
                _provider_debug(
                    provider="openai",
                    model=self.model,
                    api_mode="chat_completions",
                    generation_mode=generation_mode,
                    structured_request_attempted=True,
                    structured_output_used=structured_output_used,
                    exception=exc,
                ),
            ) from exc

        if message.get("refusal"):
            return StructuredGenerationResult(
                parsed=None,
                raw_text=str(message["refusal"]),
                mode="refusal",
                provider_name="openai",
                structured_output_used=structured_output_used,
                model=self.model,
                failure_category="provider_refusal",
                sanitized_failure_detail=str(message["refusal"])[:300],
                provider_debug=_provider_debug(
                    provider="openai",
                    model=self.model,
                    api_mode="chat_completions",
                    generation_mode=generation_mode,
                    structured_request_attempted=True,
                    structured_output_used=structured_output_used,
                ),
                generation_mode=generation_mode,
            )
        finish_reason = choice.get("finish_reason")
        if finish_reason not in {None, "stop"}:
            return StructuredGenerationResult(
                parsed=None,
                raw_text=message.get("content"),
                mode="incomplete",
                provider_name="openai",
                structured_output_used=structured_output_used,
                model=self.model,
                failure_category="incomplete_response",
                provider_debug=_provider_debug(
                    provider="openai",
                    model=self.model,
                    api_mode="chat_completions",
                    generation_mode=generation_mode,
                    structured_request_attempted=True,
                    structured_output_used=structured_output_used,
                    sanitized_message=f"finish_reason={finish_reason}",
                ),
                generation_mode=generation_mode,
            )
        raw = str(message.get("content", "")).strip()
        return StructuredGenerationResult(
            parsed=_extract_json_object(raw),
            raw_text=raw,
            mode="json_schema" if structured_output_used else "json_mode",
            provider_name="openai",
            structured_output_used=structured_output_used,
            model=self.model,
            provider_debug=_provider_debug(
                provider="openai",
                model=self.model,
                api_mode="chat_completions",
                generation_mode=generation_mode,
                structured_request_attempted=True,
                structured_output_used=structured_output_used,
            ),
            generation_mode=generation_mode,
        )

    def _generate_structured_with_openai_sdk(
        self,
        prompt: str,
        schema: dict,
        schema_name: str,
    ) -> StructuredGenerationResult:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url.rstrip("/"))
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format=_chat_completions_json_schema_format(schema, schema_name),
            )
        except Exception as exc:
            raise _provider_error_from_exception(
                exc,
                provider="openai",
                model=self.model,
                api_mode="chat_completions",
                generation_mode="native_structured",
                structured_request_attempted=True,
                structured_output_used=True,
            ) from exc
        return self._extract_sdk_chat_completion(response, True, "native_structured")

    def _generate_json_mode_with_openai_sdk(
        self,
        prompt: str,
        schema: dict,
        schema_name: str,
        prior_debug: dict | None = None,
    ) -> StructuredGenerationResult:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url.rstrip("/"))
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": _json_mode_prompt(prompt, schema, schema_name)}
                ],
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            raise _provider_error_from_exception(
                exc,
                provider="openai",
                model=self.model,
                api_mode="chat_completions",
                generation_mode="json_mode",
                structured_request_attempted=True,
                structured_output_used=False,
            ) from exc
        result = self._extract_sdk_chat_completion(response, False, "json_mode")
        if prior_debug:
            result.provider_debug["native_structured_failure"] = prior_debug
        return result

    def _extract_sdk_chat_completion(
        self,
        response,
        structured_output_used: bool,
        generation_mode: str,
    ) -> StructuredGenerationResult:
        try:
            choice = response.choices[0]
            message = choice.message
        except (AttributeError, IndexError, TypeError) as exc:
            raise ProviderStructuredOutputError(
                "response_extraction_error",
                "could not extract SDK chat completion message",
                _provider_debug(
                    provider="openai",
                    model=self.model,
                    api_mode="chat_completions",
                    generation_mode=generation_mode,
                    structured_request_attempted=True,
                    structured_output_used=structured_output_used,
                    exception=exc,
                ),
            ) from exc

        parsed = getattr(message, "parsed", None)
        refusal = getattr(message, "refusal", None)
        if refusal:
            return StructuredGenerationResult(
                parsed=None,
                raw_text=str(refusal),
                mode="refusal",
                provider_name="openai",
                structured_output_used=structured_output_used,
                model=self.model,
                failure_category="provider_refusal",
                sanitized_failure_detail=str(refusal)[:300],
                provider_debug=_provider_debug(
                    provider="openai",
                    model=self.model,
                    api_mode="chat_completions",
                    generation_mode=generation_mode,
                    structured_request_attempted=True,
                    structured_output_used=structured_output_used,
                ),
                generation_mode=generation_mode,
            )
        if getattr(choice, "finish_reason", None) not in {None, "stop"}:
            return StructuredGenerationResult(
                parsed=None,
                raw_text=getattr(message, "content", None),
                mode="incomplete",
                provider_name="openai",
                structured_output_used=structured_output_used,
                model=self.model,
                failure_category="incomplete_response",
                provider_debug=_provider_debug(
                    provider="openai",
                    model=self.model,
                    api_mode="chat_completions",
                    generation_mode=generation_mode,
                    structured_request_attempted=True,
                    structured_output_used=structured_output_used,
                    sanitized_message=f"finish_reason={getattr(choice, 'finish_reason', None)}",
                ),
                generation_mode=generation_mode,
            )
        raw = str(getattr(message, "content", "") or "").strip()
        parsed = parsed if isinstance(parsed, dict) else _extract_json_object(raw)
        return StructuredGenerationResult(
            parsed=parsed,
            raw_text=raw,
            mode="json_schema" if structured_output_used else "json_mode",
            provider_name="openai",
            structured_output_used=structured_output_used,
            model=self.model,
            provider_debug=_provider_debug(
                provider="openai",
                model=self.model,
                api_mode="chat_completions",
                generation_mode=generation_mode,
                structured_request_attempted=True,
                structured_output_used=structured_output_used,
            ),
            generation_mode=generation_mode,
        )


@dataclass
class MockProvider:
    response: str
    mode_name: str = field(default="mock", init=False)

    def generate(self, prompt: str) -> str:
        return self.response

    def generate_structured(
        self,
        prompt: str,
        schema: dict,
        schema_name: str,
    ) -> StructuredGenerationResult:
        return StructuredGenerationResult(
            parsed=_extract_json_object(self.response),
            raw_text=self.response,
            mode="json_prompt",
            provider_name=self.mode_name,
            structured_output_used=False,
            provider_debug=_provider_debug(
                provider=self.mode_name,
                model=None,
                api_mode="mock",
                generation_mode="text_json",
                structured_request_attempted=False,
                structured_output_used=False,
            ),
            generation_mode="text_json",
        )


@dataclass
class MockStructuredProvider:
    results: list[StructuredGenerationResult]
    mode_name: str = field(default="mock", init=False)

    def generate(self, prompt: str) -> str:
        result = self.generate_structured(prompt, {}, "mock")
        return result.raw_text or json.dumps(result.parsed or {})

    def generate_structured(
        self,
        prompt: str,
        schema: dict,
        schema_name: str,
    ) -> StructuredGenerationResult:
        if len(self.results) == 1:
            return self.results[0]
        return self.results.pop(0)


def _chat_completions_json_schema_format(schema: dict, schema_name: str) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_name,
            "strict": True,
            "schema": schema,
        },
    }


def _json_mode_prompt(prompt: str, schema: dict, schema_name: str) -> str:
    return (
        f"{prompt}\n\n"
        f"Return exactly one JSON object named {schema_name} matching this JSON Schema. "
        "No markdown, no prose, no surrounding code fences.\n"
        f"{json.dumps(schema, indent=2)}"
    )


def _provider_debug(
    provider: str,
    model: str | None,
    api_mode: str,
    generation_mode: str,
    structured_request_attempted: bool,
    structured_output_used: bool,
    http_status: int | None = None,
    error_code: str | None = None,
    exception=None,
    sanitized_message: str | None = None,
) -> dict:
    if sanitized_message is None and exception is not None:
        sanitized_message = _sanitize_exception_message(exception)
    return {
        "provider": provider,
        "model": model,
        "api_mode": api_mode,
        "generation_mode": generation_mode,
        "structured_request_attempted": structured_request_attempted,
        "structured_output_used": structured_output_used,
        "http_status": http_status,
        "error_code": error_code,
        "exception_type": type(exception).__name__ if exception is not None else None,
        "sanitized_message": sanitized_message,
    }


def _provider_error_from_exception(
    exc,
    provider: str,
    model: str | None,
    api_mode: str,
    generation_mode: str,
    structured_request_attempted: bool,
    structured_output_used: bool,
) -> ProviderStructuredOutputError:
    status = _http_status(exc)
    code = _error_code(exc)
    message = _sanitize_exception_message(exc)
    category = _error_category(exc, status, message)
    debug = _provider_debug(
        provider=provider,
        model=model,
        api_mode=api_mode,
        generation_mode=generation_mode,
        structured_request_attempted=structured_request_attempted,
        structured_output_used=structured_output_used,
        http_status=status,
        error_code=code,
        exception=exc,
        sanitized_message=message,
    )
    return ProviderStructuredOutputError(category, message, debug)


def _http_status(exc) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is not None:
        return int(status)
    if isinstance(exc, error.HTTPError):
        return int(exc.code)
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return int(status) if status is not None else None


def _error_code(exc) -> str | None:
    code = getattr(exc, "code", None)
    if code is not None and not isinstance(code, int):
        return str(code)
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error_body = body.get("error", body)
        if isinstance(error_body, dict) and error_body.get("code"):
            return str(error_body["code"])
    return None


def _error_category(exc, status: int | None, message: str) -> str:
    lowered = message.lower()
    exc_name = type(exc).__name__.lower()
    if status in {401, 403}:
        return "provider_auth_error"
    if status == 429:
        return "provider_rate_limit"
    if "timeout" in exc_name or "timed out" in lowered or "timeout" in lowered:
        return "provider_timeout"
    if "api key" in lowered and ("missing" in lowered or "invalid" in lowered):
        return "sdk_configuration_error"
    if "model" in lowered and ("does not support" in lowered or "unsupported" in lowered):
        return "unsupported_model"
    if any(term in lowered for term in ("json_schema", "response_format", "structured output")) and any(
        term in lowered for term in ("does not support", "unsupported", "not supported")
    ):
        return "unsupported_structured_output"
    if status is not None:
        return "provider_http_error"
    return "provider_error"


def _sanitize_exception_message(exc) -> str:
    message = str(exc).replace("\n", " ").strip()
    message = re.sub(r"Bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [redacted]", message)
    message = re.sub(r"sk-[A-Za-z0-9_-]+", "sk-[redacted]", message)
    return message[:500]


def _get_env(*names: str) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


def get_provider_from_env() -> tuple[str, Provider | None]:
    provider_name = os.getenv("BIOAGENTS_LLM_PROVIDER", "").strip().lower()

    if provider_name == "ollama":
        model = _get_env("BIOAGENTS_OLLAMA_MODEL", "BIOAGENTS_LLM_MODEL")
        if not model:
            return "fallback", None
        base_url = _get_env("BIOAGENTS_OLLAMA_BASE_URL", "BIOAGENTS_LLM_BASE_URL")
        if not base_url:
            base_url = "http://localhost:11434"
        return "ollama", OllamaProvider(model=model, base_url=base_url)

    base_url = _get_env("BIOAGENTS_OPENAI_BASE_URL", "BIOAGENTS_LLM_BASE_URL")
    api_key = _get_env("BIOAGENTS_OPENAI_API_KEY", "BIOAGENTS_LLM_API_KEY")
    model = _get_env("BIOAGENTS_OPENAI_MODEL", "BIOAGENTS_LLM_MODEL")

    if not base_url or not api_key or not model:
        return "fallback", None

    return "openai", OpenAICompatibleProvider(
        base_url=base_url,
        api_key=api_key,
        model=model,
    )


def provider_from_env() -> Provider | None:
    _, provider = get_provider_from_env()
    return provider
