"""Chat behaviour, observed only through what reaches the fake API.

Async methods are called via `asyncio.run(chat.chat(...))`.
Prefer asserting on `fake_api.messages.calls` over reading `chat._messages`:
test what is sent, not how it is stored.
"""
import asyncio

import pytest

from adapter.chat import Chat


def test_first_turn_sends_only_user_message(chat, fake_api, user_message):
    """One call; it carries exactly the user message."""
    msg = user_message('test')
    asyncio.run(chat.chat(msg))

    assert len(fake_api.messages.calls) == 1
    assert len(fake_api.messages.calls[0]) == 1
    assert fake_api.messages.calls[0][0] == msg


def test_third_turn_sends_full_history_in_order(chat, fake_api, user_message):
    """After 3 turns: call sizes are 1, 3, 5; roles on the 3rd call are u, a, u, a, u."""
    [asyncio.run(chat.chat(user_message(msg))) for msg in ('one', 'two', 'three')]
    assert len(fake_api.messages.calls) == 3

    assert len(fake_api.messages.calls[0]) == 1
    assert len(fake_api.messages.calls[1]) == 3
    assert len(fake_api.messages.calls[2]) == 5

    last_order = [msg['role'][0] for msg in fake_api.messages.calls[2]]
    assert last_order == ['u', 'a', 'u', 'a', 'u'], last_order
    assert [msg['content'] for msg in fake_api.messages.calls[2] if msg['role'] == 'user'] == ['one', 'two', 'three']


def test_chat_raise_on_invalid_role(chat, fake_api, assistant_message):
    with pytest.raises(ValueError):
        asyncio.run(chat.chat(assistant_message('test')))

    assert len(fake_api.messages.calls) == 0


def test_previous_answer_is_resent_as_assistant(chat, fake_api, user_message, fake_response):
    """The fake's answer from turn N is the assistant message in the call of turn N+1."""
    response = fake_response('hello')
    fake_api.messages.script = [response]

    asyncio.run(chat.chat(user_message('one')))
    asyncio.run(chat.chat(user_message('two')))

    assistant = fake_api.messages.calls[1][1]
    assert assistant['role'] == 'assistant'
    assert assistant['content'] == response.content


def test_system_prompt_is_sent(chat, fake_api, user_message, system_prompt):
    """`system` kwarg equals the prompt the Chat was created with."""
    msg = user_message('test')
    asyncio.run(chat.chat(msg))

    assert fake_api.messages.kwargs[0]['system'] == system_prompt


def test_failed_turn_does_not_change_history(chat, fake_api, user_message, fake_response):
    """Turn 1 ok, turn 2 raises, turn 3 ok -> turn 3 sends 3 messages, not 5."""
    fake_api.messages.script = [fake_response('ok'), RuntimeError('boom')]

    asyncio.run(chat.chat(user_message('one')))
    with pytest.raises(RuntimeError):
        asyncio.run(chat.chat(user_message('lost')))
    asyncio.run(chat.chat(user_message('three')))

    last_call = fake_api.messages.calls[-1]
    assert len(last_call) == 3
    assert [m['content'] for m in last_call if m['role'] == 'user'] == ['one', 'three']


def test_clear_resets_history(chat, fake_api, user_message):
    """2 turns, clear(), 1 turn -> last call has 1 message."""
    msg = user_message('test')
    [asyncio.run(chat.chat(msg)) for _ in range(2)]
    chat.clear()
    asyncio.run(chat.chat(msg))
    assert len(fake_api.messages.calls[-1]) == 1


def test_two_chats_on_one_client_are_isolated(client, fake_api, user_message, fake_response):
    """Two Chat objects, different system prompts, interleaved turns -> no history or prompt leaks."""
    first_chat = Chat(adapter=client, system_prompt='system 1')
    second_chat = Chat(adapter=client, system_prompt='system 2')

    asyncio.run(first_chat.chat(user_message('one')))
    asyncio.run(second_chat.chat(user_message('two')))
    asyncio.run(first_chat.chat(user_message('three')))

    assert fake_api.messages.calls[0] == [user_message('one')]
    assert fake_api.messages.calls[1] == [user_message('two')]
    # first chat's history survived the second chat's turn and holds only its own answer
    assert fake_api.messages.calls[2] == [
        user_message('one'),
        {'role': 'assistant', 'content': fake_response('answer 1').content},
        user_message('three'),
    ]
    assert [kw['system'] for kw in fake_api.messages.kwargs] == ['system 1', 'system 2', 'system 1']
