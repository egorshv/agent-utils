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
