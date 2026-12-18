"""AnthropicAdapter: thin transport, checked against the fake API."""
import asyncio

import pytest
from pydantic import BaseModel

from anthropic import omit

from adapter.meta import SupportedModels
from errors import StructuredOutputError


def test_make_turn_passes_request_params(client, fake_api, user_message):
    """model, max_tokens, system and messages reach `create` unchanged."""
    messages = [user_message('hi')]

    asyncio.run(client.make_turn(messages=messages, system_prompt='sys'))

    assert fake_api.messages.calls == [messages]
    assert fake_api.messages.kwargs == [
        {'model': SupportedModels.HAIKU, 'max_tokens': 1024, 'system': 'sys', 'tools': omit},
    ]


def test_make_turn_rejects_empty_messages(client, fake_api):
    """[] -> ValueError, and the API is never called."""
    with pytest.raises(ValueError):
        asyncio.run(client.make_turn(messages=[]))

    assert fake_api.messages.calls == []


async def collect(events) -> list:
    return [event async for event in events]


def test_streaming_yields_events_in_order_and_passes_params(client, fake_api, user_message):
    """Events come out one by one, in order; request params reach `stream`."""
    messages = [user_message('hi')]
    fake_api.messages.stream_events = ['e1', 'e2', 'e3']

    events = asyncio.run(collect(client.make_turn_with_streaming(messages=messages, system_prompt='sys')))

    assert events == ['e1', 'e2', 'e3']
    assert fake_api.messages.calls == [messages]
    assert fake_api.messages.kwargs == [
        {'model': SupportedModels.HAIKU, 'max_tokens': 1024, 'system': 'sys', 'tools': omit},
    ]


def test_omitted_system_and_tools_are_not_sent_as_null(client, fake_api, user_message):
    """No system prompt / no tools -> SDK's `omit` sentinel, not None or []."""
    asyncio.run(client.make_turn(messages=[user_message('hi')], tools=[]))

    assert fake_api.messages.kwargs[0]['system'] is omit
    assert fake_api.messages.kwargs[0]['tools'] is omit


def test_streaming_rejects_empty_messages_at_call(client, fake_api):
    """[] -> ValueError right at the call, before any iteration; the API is never called."""
    with pytest.raises(ValueError):
        client.make_turn_with_streaming(messages=[])

    assert fake_api.messages.calls == []


class Answer(BaseModel):
    value: int


def test_parse_passes_request_params(client, fake_api, user_message, fake_response):
    """Goes through `messages.parse` with model, max_tokens, system and the schema; returns its result."""
    messages = [user_message('hi')]
    response = fake_response('{"value": 1}')
    fake_api.messages.script = [response]

    result = asyncio.run(client.parse(messages=messages, output_format=Answer, system_prompt='sys'))

    assert result is response
    assert fake_api.messages.parse_calls == 1
    assert fake_api.messages.calls == [messages]
    assert fake_api.messages.kwargs == [
        {'model': SupportedModels.HAIKU, 'max_tokens': 1024, 'system': 'sys', 'tools': omit, 'output_format': Answer},
    ]


def test_parse_rejects_empty_messages(client, fake_api):
    """[] -> ValueError, and the API is never called."""
    with pytest.raises(ValueError):
        asyncio.run(client.parse(messages=[], output_format=Answer))

    assert fake_api.messages.calls == []


def test_parse_wraps_validation_error(client, fake_api, user_message, validation_error):
    """Output that doesn't match the schema -> StructuredOutputError, cause preserved."""
    fake_api.messages.script = [validation_error]

    with pytest.raises(StructuredOutputError) as exc_info:
        asyncio.run(client.parse(messages=[user_message('hi')], output_format=Answer))

    assert exc_info.value.__cause__ is validation_error


def test_parse_lets_other_errors_through(client, fake_api, user_message):
    """Non-validation errors (e.g. API errors) are not hidden behind StructuredOutputError."""
    fake_api.messages.script = [RuntimeError('api down')]

    with pytest.raises(RuntimeError):
        asyncio.run(client.parse(messages=[user_message('hi')], output_format=Answer))
