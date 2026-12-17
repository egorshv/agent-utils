import contextlib
from types import SimpleNamespace
from typing import Callable

import pytest
from pydantic import BaseModel, ValidationError
from anthropic.types import UserMessageParam, AssistantMessageParam

from adapter.adapter import AnthropicAdapter
from adapter.meta import SupportedModels


def make_response(text: str) -> SimpleNamespace:
    """Minimal stand-in for `anthropic.types.Message`: Chat reads only `.content`."""
    return SimpleNamespace(content=[{'type': 'text', 'text': text}])


class FakeMessages:
    """Stands in for `AsyncAnthropic().messages`.

    `calls[i]` / `kwargs[i]` — what the i-th call sent (failed calls included).
    `script` — what the next calls return, in order: a response is returned,
    an exception is raised (simulates an API error). Empty script -> "answer N",
    where N is the call number.
    `stream_events` — what `stream(...)` yields, in order.
    `parse_calls` — how many of the calls went through `parse(...)`.
    """

    def __init__(self):
        self.calls: list[list] = []
        self.kwargs: list[dict] = []
        self.script: list[SimpleNamespace | Exception] = []
        self.stream_events: list = []
        self.parse_calls = 0

    async def create(self, **kwargs):
        self.calls.append(kwargs['messages'].copy())
        self.kwargs.append({k: v for k, v in kwargs.items() if k != 'messages'})

        if self.script:
            outcome = self.script.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return make_response(f'answer {len(self.calls)}')

    async def parse(self, **kwargs):
        """Same recording and `script` as `create`; counted in `parse_calls`."""
        self.parse_calls += 1
        return await self.create(**kwargs)

    @contextlib.asynccontextmanager
    async def stream(self, **kwargs):
        """Same recording as `create`; yields `stream_events` one by one."""
        self.calls.append(kwargs['messages'].copy())
        self.kwargs.append({k: v for k, v in kwargs.items() if k != 'messages'})
        yield FakeStream(self.stream_events)


class FakeStream:
    """Stands in for `AsyncMessageStream`: only `async for` is used."""

    def __init__(self, events: list):
        self._events = events

    async def __aiter__(self):
        for event in self._events:
            yield event


class FakeAsyncAnthropic:
    def __init__(self):
        self.messages = FakeMessages()


@pytest.fixture
def fake_response() -> Callable[[str], SimpleNamespace]:
    """Factory: `fake_response('hi')` -> item for `fake_api.messages.script`."""
    return make_response


@pytest.fixture
def user_message() -> Callable[[str], UserMessageParam]:
    """Factory: `user_message('hi')` -> user message for `chat.chat(...)`."""
    return lambda text: UserMessageParam(role='user', content=text)

@pytest.fixture
def assistant_message() -> Callable[[str], AssistantMessageParam]:
    return lambda text: AssistantMessageParam(role='assistant', content=text)


@pytest.fixture
def fake_api() -> FakeAsyncAnthropic:
    return FakeAsyncAnthropic()


@pytest.fixture
def client(fake_api: FakeAsyncAnthropic) -> AnthropicAdapter:
    return AnthropicAdapter(model=SupportedModels.HAIKU, max_tokens=1024, client=fake_api)


class _Answer(BaseModel):
    value: int


@pytest.fixture
def validation_error() -> ValidationError:
    """What the SDK raises when the model output doesn't match `output_format`."""
    try:
        _Answer.model_validate_json('{"value": ')
    except ValidationError as e:
        return e
