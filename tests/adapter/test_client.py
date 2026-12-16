"""AnthropicAdapter: thin transport, checked against the fake API."""
import asyncio

import pytest

from adapter.meta import SupportedModels


def test_make_turn_passes_request_params(client, fake_api, user_message):
    """model, max_tokens, system and messages reach `create` unchanged."""
    messages = [user_message('hi')]

    asyncio.run(client.make_turn(messages=messages, system_prompt='sys'))

    assert fake_api.messages.calls == [messages]
    assert fake_api.messages.kwargs == [
        {'model': SupportedModels.HAIKU, 'max_tokens': 1024, 'system': 'sys'},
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
        {'model': SupportedModels.HAIKU, 'max_tokens': 1024, 'system': 'sys'},
    ]


def test_streaming_rejects_empty_messages_at_call(client, fake_api):
    """[] -> ValueError right at the call, before any iteration; the API is never called."""
    with pytest.raises(ValueError):
        client.make_turn_with_streaming(messages=[])

    assert fake_api.messages.calls == []
