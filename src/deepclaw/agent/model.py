"""Model providers and the common interface used by DeepClaw agents.

The module separates three concerns: :class:`Model` is the provider-neutral
surface (system prompt, tools, one completion call), :class:`OpenAIModel`
implements it through the OpenAI Chat Completions API, and
:class:`DeepSeekModel` fixes the DeepSeek endpoint and its thinking-mode
options. Conversation state is never stored here; callers pass the message
history on every call.

Typical use::

    from deepclaw.agent import DeepSeekModel

    model = DeepSeekModel("You are a precise assistant.", thinking=False)
    reply = model.generate([{"role": "user", "content": "Hello"}])

The ``openai`` package is imported lazily, so importing DeepClaw stays cheap.
DeepClaw declares ``openai>=3.66.0`` as a runtime dependency; for a manual
install, use ``pip install "openai>=3.66.0"``.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DeepSeekModel",
    "FunctionTool",
    "Message",
    "Model",
    "ModelError",
    "ModelResponse",
    "OpenAIModel",
    "Tool",
    "ToolCall",
]

# A provider-neutral chat message. The concrete keys follow the OpenAI
# Chat Completions convention because both supported providers accept it.
Message = dict[str, Any]

_FUNCTION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class ModelError(RuntimeError):
    """Raised when a provider returns an unusable completion.

    Transport and authentication failures are raised by the provider SDK and
    are not wrapped. This error is reserved for structurally invalid responses,
    such as an empty ``choices`` list.
    """


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A single tool call requested by a model.

    ``arguments`` holds parsed JSON arguments, while ``raw_arguments`` keeps
    the exact string returned by the provider so it can be echoed back in the
    assistant message. When parsing fails, ``argument_error`` explains why and
    ``arguments`` is empty; callers should report that error to the model
    instead of executing the call.
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    argument_error: str | None = None

    def to_message(self) -> dict[str, Any]:
        """Return this call in assistant-message form.

        The result is the ``tool_calls`` item shape accepted by OpenAI-
        compatible chat APIs. The original argument string is preserved when
        available, otherwise the parsed arguments are serialized as JSON.
        """
        raw = self.raw_arguments or json.dumps(self.arguments, ensure_ascii=False)
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": raw},
        }


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """A normalized, non-streaming completion returned by a model.

    ``content`` is the final answer text (possibly empty when the model only
    asked for tools), ``tool_calls`` lists requested calls, and ``reasoning``
    carries provider-exposed thinking text such as DeepSeek's
    ``reasoning_content``. ``usage`` is a plain dictionary when the provider
    reported token counts, and ``raw`` keeps the original SDK object.
    """

    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning: str = ""
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    raw: Any = field(default=None, repr=False, compare=False)

    @property
    def has_tool_calls(self) -> bool:
        """Return whether the model requested at least one tool call.

        Use this instead of testing ``tool_calls`` truthiness so callers do not
        depend on the tuple representation.
        """
        return bool(self.tool_calls)


class Tool(ABC):
    """Base class for a model-callable tool.

    Subclasses declare a unique ``name``, a human-readable ``description``,
    and a JSON-Schema ``parameters`` object, then implement :meth:`run`. The
    model layer only turns tools into provider schemas; executing them is the
    caller's responsibility, which keeps this abstraction provider-neutral.

    Example::

        class Clock(Tool):
            def __init__(self):
                super().__init__("clock", "Return the current time.",
                                 {"type": "object", "properties": {}})

            def run(self, arguments):
                return "2026-01-01T00:00:00Z"
    """

    def __init__(
        self,
        name: str,
        description: str,
        parameters: Mapping[str, Any] | None = None,
    ) -> None:
        """Create a tool with a provider-compatible name and schema.

        ``name`` must contain only letters, digits, underscores, or hyphens and
        be at most 128 characters. ``parameters`` defaults to an object schema
        with no properties. The schema is copied to prevent later mutation.
        """
        if not isinstance(name, str) or not _FUNCTION_NAME_RE.fullmatch(name):
            raise ValueError(
                "tool name must contain only letters, digits, '_' or '-' "
                "and be at most 128 characters"
            )
        if not isinstance(description, str) or not description.strip():
            raise ValueError("tool description must be a non-empty string")
        if parameters is None:
            parameters = {"type": "object", "properties": {}}
        if not isinstance(parameters, Mapping):
            raise TypeError("tool parameters must be a mapping")
        self.name = name
        self.description = description.strip()
        self.parameters = deepcopy(dict(parameters))

    def schema(self) -> dict[str, Any]:
        """Return the OpenAI-style function schema for this tool.

        A fresh copy is returned so the caller can modify or serialize it
        without mutating the tool definition held by the model.
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": deepcopy(self.parameters),
            },
        }

    @abstractmethod
    def run(self, arguments: Mapping[str, Any]) -> Any:
        """Execute the tool with parsed arguments.

        Implementations receive a dictionary that should match ``parameters``.
        Returned values are converted to text by the agent; string results are
        preferred. Raising an exception is allowed because the agent reports
        tool failures back to the model instead of aborting the conversation.
        """

    def __call__(self, **arguments: Any) -> Any:
        """Execute the tool with keyword arguments.

        This is a convenience wrapper around :meth:`run` for direct use from
        Python code. Model-driven calls always go through ``run`` with a
        dictionary so the agent can validate the arguments first.
        """
        return self.run(arguments)

    def __repr__(self) -> str:
        """Return a concise representation showing the tool name.

        The schema and description are omitted because they can be long; the
        name is enough to identify the tool in logs.
        """
        return f"{type(self).__name__}(name={self.name!r})"


class FunctionTool(Tool):
    """Tool implementation backed by a plain Python callable.

    This is the low-boilerplate way to expose a function to a model::

        tool = FunctionTool(
            "word_count",
            "Count words in a text.",
            {"type": "object", "properties": {"text": {"type": "string"}},
             "required": ["text"]},
            lambda text: str(len(text.split())),
        )

    The callable is invoked with the parsed argument dictionary as keyword
    arguments. Its return value is passed through unchanged to the agent.
    """

    def __init__(
        self,
        name: str,
        description: str,
        parameters: Mapping[str, Any] | None,
        function: Any,
    ) -> None:
        """Wrap ``function`` as a tool with the supplied schema.

        ``function`` must be callable and accept keyword arguments matching the
        declared parameter names. Schema validation is the caller's job; the
        agent reports Python argument errors back to the model as tool errors.
        """
        super().__init__(name, description, parameters)
        if not callable(function):
            raise TypeError("function must be callable")
        self._function = function

    def run(self, arguments: Mapping[str, Any]) -> Any:
        """Call the wrapped function with the parsed arguments.

        No argument filtering or default filling is performed, so the model
        must follow the declared schema. Exceptions propagate to the agent,
        which converts them into a tool-result message for the model.
        """
        return self._function(**dict(arguments))

    def __repr__(self) -> str:
        """Return a representation that names the wrapped callable.

        The callable representation is included to make debugging a mistaken
        function binding easier; no arguments are evaluated.
        """
        return f"FunctionTool(name={self.name!r}, function={self._function!r})"


class Model(ABC):
    """Provider-neutral model interface used by :class:`deepclaw.Agent`.

    A model owns a system prompt and an optional registry of tools, but it does
    not keep conversation history. Every :meth:`generate` call receives the
    full message list from the caller and performs exactly one non-streaming
    completion. This makes history ownership explicit and lets an agent decide
    what context should be sent.

    Subclasses implement :meth:`generate` for a concrete provider. The base
    class supplies tool registration and a default assistant-message builder so
    provider subclasses only add their own wire-format details.
    """

    def __init__(
        self,
        system_prompt: str,
        tools: Iterable[Tool] | None = None,
    ) -> None:
        """Create a model with a system prompt and optional tools.

        ``system_prompt`` may be empty when the caller wants no system message.
        Tools are registered by name; later registrations with the same name
        replace earlier ones. No network client is created here.
        """
        if not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string")
        self._system_prompt = system_prompt
        self._tools: dict[str, Tool] = {}
        if tools is not None:
            self.add_tools(tools)

    @property
    def system_prompt(self) -> str:
        """Return the system prompt sent with every completion.

        The prompt is owned by the model, not by the conversation history, and
        can be changed with the setter for the next call.
        """
        return self._system_prompt

    @system_prompt.setter
    def system_prompt(self, value: str) -> None:
        """Replace the system prompt used by subsequent calls.

        ``value`` must be a string; an empty string means no system message
        will be prepended by OpenAI-compatible implementations.
        """
        if not isinstance(value, str):
            raise TypeError("system_prompt must be a string")
        self._system_prompt = value

    @property
    def tools(self) -> tuple[Tool, ...]:
        """Return the registered tools in registration order.

        The tuple is a snapshot; use :meth:`add_tool` and :meth:`remove_tool`
        to change the registry.
        """
        return tuple(self._tools.values())

    def add_tool(self, tool: Tool) -> None:
        """Register one tool, replacing any tool with the same name.

        The tool object is stored by reference. Registering a tool does not
        execute it; the caller or agent remains responsible for running calls
        returned in :class:`ModelResponse`.
        """
        if not isinstance(tool, Tool):
            raise TypeError("tool must be a Tool instance")
        self._tools[tool.name] = tool

    def add_tools(self, tools: Iterable[Tool]) -> None:
        """Register several tools in iteration order.

        Each item must be a :class:`Tool`. Duplicate names follow the same
        replace-on-register rule as :meth:`add_tool`.
        """
        for tool in tools:
            self.add_tool(tool)

    def remove_tool(self, name: str) -> Tool | None:
        """Remove and return a registered tool by name.

        ``None`` is returned when no tool has that name. The removal affects
        only this model's registry; the tool object itself is not modified.
        """
        return self._tools.pop(name, None)

    def get_tool(self, name: str) -> Tool | None:
        """Return a registered tool by name, or ``None`` when absent.

        This is useful for dispatching tool calls without exposing the
        internal registry dictionary.
        """
        return self._tools.get(name)

    def tool_schemas(self, tools: Iterable[Tool] | None = None) -> list[dict[str, Any]]:
        """Return provider schemas for the selected tools.

        ``tools`` defaults to the registered registry. Passing an empty
        iterable produces an empty list, which lets a caller explicitly request
        a completion without tools.
        """
        selected = self.tools if tools is None else tuple(tools)
        schemas: list[dict[str, Any]] = []
        for tool in selected:
            if not isinstance(tool, Tool):
                raise TypeError("every item must be a Tool instance")
            schemas.append(tool.schema())
        return schemas

    def assistant_message(self, response: ModelResponse) -> Message:
        """Build the assistant message needed to continue a tool loop.

        Providers that must replay extra fields (for example DeepSeek's
        ``reasoning_content``) override this method. The default includes the
        final content and any requested tool calls.
        """
        message: Message = {
            "role": "assistant",
            "content": response.content or None,
        }
        if response.tool_calls:
            message["tool_calls"] = [call.to_message() for call in response.tool_calls]
        return message

    @abstractmethod
    def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Iterable[Tool | Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        system_prompt: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> ModelResponse:
        """Run one non-streaming completion and return normalized output.

        ``messages`` contains user, assistant, and tool messages in provider
        order and must not contain a system message; the model's own system
        prompt (or ``system_prompt`` when supplied) is prepended automatically.
        ``tools=None`` uses the registered tool set, while an empty iterable
        disables tools for this call. ``system_prompt`` overrides the model's
        prompt for this call only. Providers may use ``extra_body`` to pass
        vendor-specific request fields.
        """

    def __repr__(self) -> str:
        """Return a concise representation of the model and its prompt size.

        Only the prompt character count and registered tool names are shown,
        which is enough for logging without exposing prompt text.
        """
        return (
            f"{type(self).__name__}(system_prompt_chars={len(self._system_prompt)}, "
            f"tools={list(self._tools)})"
        )


class OpenAIModel(Model):
    """Model implementation for the OpenAI Chat Completions API.

    This adapter supports any OpenAI-compatible endpoint through ``base_url``,
    including gateways and local servers. It intentionally uses the classic
    ``chat.completions`` route rather than the Responses API. A pre-built
    ``client`` can be injected, which is useful for tests or for sharing a
    client across models.

    The ``openai`` package is imported only when a client is actually created.
    API keys fall back to the SDK's normal ``OPENAI_API_KEY`` environment
    variable.
    """

    DEFAULT_MODEL = "gpt-4o-mini"

    def __init__(
        self,
        system_prompt: str,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        organization: str | None = None,
        timeout: float | None = 60.0,
        max_retries: int = 2,
        client: Any | None = None,
        tools: Iterable[Tool] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        """Create an OpenAI-compatible model wrapper.

        ``model`` is the provider model name, ``api_key``/``base_url``/
        ``organization`` configure the SDK client, and ``client`` bypasses
        client construction entirely. ``temperature``, ``max_tokens``, and
        ``extra_body`` are defaults for every :meth:`generate` call and can be
        overridden per call. No request is made during construction.
        """
        super().__init__(system_prompt, tools)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if temperature is not None:
            _validate_temperature(temperature)
        if max_tokens is not None:
            _validate_max_tokens(max_tokens)
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise TypeError("max_retries must be an integer")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if extra_body is not None and not isinstance(extra_body, Mapping):
            raise TypeError("extra_body must be a mapping")

        self.model = model.strip()
        self._base_url = base_url
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._extra_body = deepcopy(dict(extra_body)) if extra_body else {}

        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - depends on install
                raise ImportError(
                    "OpenAIModel requires the 'openai' package; "
                    "install it with 'pip install \"openai>=3.66.0\"'."
                ) from exc
            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                organization=organization,
                timeout=timeout,
                max_retries=max_retries,
            )
        self._client = client

    @property
    def client(self) -> Any:
        """Return the underlying OpenAI SDK client.

        The object is exposed for advanced configuration and testing. The
        adapter does not inspect or wrap it beyond calling
        ``chat.completions.create``.
        """
        return self._client

    @property
    def base_url(self) -> str | None:
        """Return the configured endpoint, or ``None`` for the SDK default.

        DeepSeek subclasses always return their fixed endpoint. A model built
        around an injected client reports the value passed to the constructor,
        which may be ``None`` even if that client uses a custom base URL.
        """
        return self._base_url

    def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Iterable[Tool | Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        system_prompt: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> ModelResponse:
        """Send one Chat Completions request and normalize the reply.

        The system prompt is prepended as a ``system`` message. Tool schemas
        are taken from the registry when ``tools`` is ``None``, from the given
        iterable otherwise, and are omitted from the request when empty. The
        method performs a single API call; tool execution and follow-up calls
        belong to the agent loop.
        """
        prepared = self._prepare_messages(messages, system_prompt)
        tool_specs = self._resolve_tools(tools)

        params: dict[str, Any] = {"model": self.model, "messages": prepared}
        if tool_specs:
            params["tools"] = tool_specs
            if tool_choice is not None:
                params["tool_choice"] = tool_choice
        elif tool_choice is not None:
            raise ValueError("tool_choice requires at least one tool")

        selected_temperature = self._temperature if temperature is None else temperature
        if selected_temperature is not None:
            _validate_temperature(selected_temperature)
            params["temperature"] = selected_temperature

        selected_max_tokens = self._max_tokens if max_tokens is None else max_tokens
        if selected_max_tokens is not None:
            _validate_max_tokens(selected_max_tokens)
            params["max_tokens"] = selected_max_tokens

        if response_format is not None:
            if not isinstance(response_format, Mapping):
                raise TypeError("response_format must be a mapping")
            params["response_format"] = dict(response_format)

        merged_extra = deepcopy(self._extra_body)
        if extra_body is not None:
            if not isinstance(extra_body, Mapping):
                raise TypeError("extra_body must be a mapping")
            merged_extra.update(deepcopy(dict(extra_body)))
        if merged_extra:
            params["extra_body"] = merged_extra

        raw = self._client.chat.completions.create(**params)
        return _parse_completion(raw)

    def _prepare_messages(
        self,
        messages: Sequence[Message],
        system_prompt: str | None,
    ) -> list[Message]:
        """Return provider-ready messages with the system prompt prepended.

        Conversation messages are copied so the caller's list is never
        mutated. A ``system`` entry in ``messages`` is rejected because system
        text has a single owner: the model's prompt or the per-call override.
        """
        if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
            raise TypeError("messages must be a sequence of message mappings")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or None")

        prompt = self._system_prompt if system_prompt is None else system_prompt
        prepared: list[Message] = []
        if prompt:
            prepared.append({"role": "system", "content": prompt})

        for message in messages:
            if not isinstance(message, Mapping):
                raise TypeError("each message must be a mapping")
            item = dict(message)
            role = item.get("role")
            if role == "system":
                raise ValueError(
                    "messages must not contain a system message; "
                    "use the model's system_prompt or the system_prompt argument"
                )
            if role not in ("user", "assistant", "tool"):
                raise ValueError(f"unsupported message role: {role!r}")
            prepared.append(item)
        return prepared

    def _resolve_tools(
        self,
        tools: Iterable[Tool | Mapping[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Convert registered tools or caller-supplied specs into request JSON.

        ``None`` means "use the registry"; an empty iterable means "no tools".
        Raw mappings are copied and passed through for callers that need
        features not exposed by :class:`Tool`.
        """
        selected = self.tools if tools is None else tuple(tools)
        specs: list[dict[str, Any]] = []
        for item in selected:
            if isinstance(item, Tool):
                specs.append(item.schema())
            elif isinstance(item, Mapping):
                specs.append(deepcopy(dict(item)))
            else:
                raise TypeError("each tool must be a Tool or a schema mapping")
        return specs


class DeepSeekModel(OpenAIModel):
    """OpenAI-compatible model configured specifically for DeepSeek.

    The endpoint is fixed to ``https://api.deepseek.com`` and the default model
    is ``deepseek-flash`` (``deepseek-v4-pro`` is also available). The API key
    falls back to the ``DEEPSEEK_API_KEY`` environment variable.

    DeepSeek enables thinking mode by default. Pass ``thinking=False`` for
    faster, cheaper non-thinking calls, or set ``reasoning_effort`` to one of
    ``none``, ``low``, ``high``, or ``max`` (``minimal``/``medium``/``xhigh``/
    ``ultra`` are accepted as service-side aliases). Thinking text is exposed through
    :attr:`ModelResponse.reasoning`, and when a tool call is made the agent's
    assistant message includes ``reasoning_content`` as DeepSeek requires for
    multi-step tool use.
    """

    BASE_URL = "https://api.deepseek.com"
    DEFAULT_MODEL = "deepseek-flash"
    _EFFORT_VALUES = {"minimal", "low", "medium", "high", "xhigh", "max", "ultra"}

    def __init__(
        self,
        system_prompt: str,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        tools: Iterable[Tool] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = 60.0,
        max_retries: int = 2,
        client: Any | None = None,
    ) -> None:
        """Create a DeepSeek model with a fixed endpoint.

        ``api_key`` defaults to ``DEEPSEEK_API_KEY``. ``thinking`` controls the
        DeepSeek ``thinking`` request field; leave it as ``None`` to keep the
        service default (thinking enabled). ``reasoning_effort`` is forwarded
        as DeepSeek's effort hint. A custom ``client`` must already point at
        DeepSeek and bypasses client construction and key validation.
        """
        if thinking is not None and not isinstance(thinking, bool):
            raise TypeError("thinking must be a bool or None")
        if reasoning_effort is not None:
            if not isinstance(reasoning_effort, str):
                raise TypeError("reasoning_effort must be a string or None")
            if reasoning_effort not in self._EFFORT_VALUES:
                allowed = ", ".join(sorted(self._EFFORT_VALUES))
                raise ValueError(f"reasoning_effort must be one of: {allowed}")

        resolved_key = api_key
        if resolved_key is None:
            resolved_key = os.environ.get("DEEPSEEK_API_KEY")
        if client is None and not resolved_key:
            raise ValueError(
                "DeepSeek API key is required; pass api_key=... or set "
                "DEEPSEEK_API_KEY."
            )

        extra_body: dict[str, Any] = {}
        if thinking is not None:
            extra_body["thinking"] = {
                "type": "enabled" if thinking else "disabled"
            }
        if reasoning_effort is not None:
            extra_body["reasoning_effort"] = reasoning_effort

        super().__init__(
            system_prompt,
            model=model,
            api_key=resolved_key,
            base_url=self.BASE_URL,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        self._thinking = thinking
        self._reasoning_effort = reasoning_effort

    @property
    def thinking(self) -> bool | None:
        """Return the configured thinking switch.

        ``None`` means the request does not send a ``thinking`` field and the
        DeepSeek service default applies.
        """
        return self._thinking

    @property
    def reasoning_effort(self) -> str | None:
        """Return the configured DeepSeek reasoning effort, if any.

        ``None`` means no effort hint is sent, leaving the service default in
        effect; the value is also forwarded on every request.
        """
        return self._reasoning_effort

    def assistant_message(self, response: ModelResponse) -> Message:
        """Return an assistant message that replays DeepSeek thinking text.

        DeepSeek requires ``reasoning_content`` to be sent back when tools are
        present, even if the thinking text itself is not shown to the user.
        The field is omitted for non-thinking responses so ordinary OpenAI
        endpoints are unaffected.
        """
        message = super().assistant_message(response)
        if response.reasoning:
            message["reasoning_content"] = response.reasoning
        return message


def _validate_temperature(value: object) -> None:
    """Validate a sampling temperature within the provider-supported range.

    OpenAI-compatible APIs accept values from 0 to 2. Booleans are rejected
    because ``True`` would otherwise be treated as the number 1.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("temperature must be a number")
    if not 0 <= float(value) <= 2:
        raise ValueError("temperature must be between 0 and 2")


def _validate_max_tokens(value: object) -> None:
    """Validate a positive output-token limit.

    The limit must be a positive integer; booleans are rejected despite being
    an ``int`` subclass.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("max_tokens must be an integer")
    if value < 1:
        raise ValueError("max_tokens must be at least 1")


def _parse_completion(raw: Any) -> ModelResponse:
    """Convert a raw OpenAI-style completion object into :class:`ModelResponse`.

    The helper accepts SDK objects and plain mappings so it also works with
    lightweight test doubles. Invalid top-level structure raises
    :class:`ModelError`; malformed individual tool arguments are preserved on
    the tool call for the agent to report.
    """
    choices = _field(raw, "choices", None)
    if not choices:
        raise ModelError("model response contained no choices")

    choice = choices[0]
    message = _field(choice, "message", None)
    if message is None:
        raise ModelError("model response contained no message")

    content = _as_text(_field(message, "content", ""))
    reasoning = _as_text(_field(message, "reasoning_content", ""))
    raw_tool_calls = _field(message, "tool_calls", None) or []

    tool_calls: list[ToolCall] = []
    for index, item in enumerate(raw_tool_calls):
        function = _field(item, "function", None)
        name = _as_text(_field(function, "name", ""))
        raw_value = _field(function, "arguments", "")
        if isinstance(raw_value, Mapping):
            raw_arguments = json.dumps(raw_value, ensure_ascii=False)
        elif raw_value is None:
            raw_arguments = ""
        else:
            raw_arguments = str(raw_value)

        arguments: dict[str, Any] = {}
        argument_error: str | None = None
        if raw_arguments.strip():
            try:
                parsed = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                argument_error = f"arguments are not valid JSON: {exc.msg}"
            else:
                if isinstance(parsed, dict):
                    arguments = parsed
                else:
                    argument_error = "arguments must decode to a JSON object"

        call_id = _as_text(_field(item, "id", "")) or f"call_{index}"
        tool_calls.append(
            ToolCall(
                id=call_id,
                name=name,
                arguments=arguments,
                raw_arguments=raw_arguments,
                argument_error=argument_error,
            )
        )

    return ModelResponse(
        content=content,
        tool_calls=tuple(tool_calls),
        reasoning=reasoning,
        finish_reason=_field(choice, "finish_reason", None),
        usage=_usage_to_dict(_field(raw, "usage", None)),
        raw=raw,
    )


def _field(value: Any, name: str, default: Any) -> Any:
    """Read ``name`` from a mapping or attribute object.

    Provider SDKs return model objects while tests often use dictionaries, so
    response parsing needs one accessor that handles both shapes.
    """
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _as_text(value: Any) -> str:
    """Coerce a provider content field into plain text.

    Chat Completions usually returns a string, but multimodal replies can use
    a list of content parts. ``None`` becomes an empty string; other values
    fall back to ``str`` so an unusual provider field never crashes parsing.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(value)


def _usage_to_dict(usage: Any) -> dict[str, Any] | None:
    """Convert provider usage information into a plain dictionary.

    SDK objects, mappings, and objects exposing ``model_dump`` are supported.
    ``None`` is preserved so callers can distinguish "not reported" from zero
    token usage.
    """
    if usage is None:
        return None
    if isinstance(usage, Mapping):
        return dict(usage)
    if hasattr(usage, "model_dump"):
        dumped = usage.model_dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    fields = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    )
    result = {name: getattr(usage, name) for name in fields if hasattr(usage, name)}
    return result or None
