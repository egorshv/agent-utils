"""Chat behaviour, observed only through what reaches the fake API.

Async methods are called via `asyncio.run(chat.chat(...))`.
Prefer asserting on `fake_api.messages.calls` over reading `chat._messages`:
test what is sent, not how it is stored.
"""
import asyncio

import pytest

from chat.chat import Chat


def test_first_turn_sends_initial_messages(chat, fake_api, user_message):
    """One call; it carries exactly the messages the chat was initialised with."""
    msg = user_message('test')
    chat.init_messages([msg])
    asyncio.run(chat.chat(tools=[]))

    assert fake_api.messages.calls == [[msg]]


def test_third_turn_sends_full_history_in_order(chat, fake_api, user_message):
    """After 3 turns: call sizes are 1, 3, 5; roles on the 3rd call are u, a, u, a, u."""
    for text in ('one', 'two', 'three'):
        chat.add_user_message(user_message(text))
        asyncio.run(chat.chat(tools=[]))

    assert [len(call) for call in fake_api.messages.calls] == [1, 3, 5]
    last_order = [msg['role'][0] for msg in fake_api.messages.calls[2]]
    assert last_order == ['u', 'a', 'u', 'a', 'u'], last_order
    assert [msg['content'] for msg in fake_api.messages.calls[2] if msg['role'] == 'user'] == ['one', 'two', 'three']


def test_previous_answer_is_resent_as_assistant(chat, fake_api, user_message, fake_response):
    """The fake's answer from turn N is the assistant message in the call of turn N+1."""
    response = fake_response('hello')
    fake_api.messages.script = [response]

    chat.add_user_message(user_message('one'))
    asyncio.run(chat.chat(tools=[]))
    chat.add_user_message(user_message('two'))
    asyncio.run(chat.chat(tools=[]))

    assistant = fake_api.messages.calls[1][1]
    assert assistant['role'] == 'assistant'
    assert assistant['content'] == response.content


def test_system_prompt_is_sent(chat, fake_api, user_message, system_prompt):
    """`system` kwarg equals the prompt the Chat was created with."""
    chat.init_messages([user_message('test')])
    asyncio.run(chat.chat(tools=[]))

    assert fake_api.messages.kwargs[0]['system'] == system_prompt


def test_failed_turn_does_not_change_history(chat, fake_api, user_message, fake_response):
    """A failed call adds no assistant message: the retry sends the same history."""
    fake_api.messages.script = [RuntimeError('boom')]
    chat.init_messages([user_message('one')])

    with pytest.raises(RuntimeError):
        asyncio.run(chat.chat(tools=[]))
    asyncio.run(chat.chat(tools=[]))

    assert fake_api.messages.calls == [[user_message('one')], [user_message('one')]]


def test_clear_resets_history(chat, fake_api, user_message):
    """2 turns, clear_messages(), 1 turn -> last call has 1 message."""
    for _ in range(2):
        chat.add_user_message(user_message('test'))
        asyncio.run(chat.chat(tools=[]))
    chat.clear_messages()
    chat.add_user_message(user_message('test'))
    asyncio.run(chat.chat(tools=[]))

    assert len(fake_api.messages.calls[-1]) == 1


def test_history_is_not_shared_with_caller(chat, user_message):
    """init_messages / get_messages work on copies: neither side can mutate the other's list."""
    initial = [user_message('one')]
    chat.init_messages(initial)
    chat.add_user_message(user_message('two'))
    assert initial == [user_message('one')]

    chat.get_messages().append(user_message('injected'))
    assert chat.get_messages() == [user_message('one'), user_message('two')]


def test_tool_results_go_in_one_user_message(chat):
    """All results of one assistant turn -> a single user message with a list of blocks."""
    results = [
        {'type': 'tool_result', 'tool_use_id': 't1', 'content': '1'},
        {'type': 'tool_result', 'tool_use_id': 't2', 'content': '2'},
    ]
    chat.add_tool_results(results)

    assert chat.get_messages() == [{'role': 'user', 'content': results}]


def test_two_chats_on_one_client_are_isolated(client, fake_api, user_message, fake_response):
    """Two Chat objects, different system prompts, interleaved turns -> no history or prompt leaks."""
    first_chat = Chat(adapter=client, system_prompt='system 1')
    second_chat = Chat(adapter=client, system_prompt='system 2')

    first_chat.add_user_message(user_message('one'))
    asyncio.run(first_chat.chat(tools=[]))
    second_chat.add_user_message(user_message('two'))
    asyncio.run(second_chat.chat(tools=[]))
    first_chat.add_user_message(user_message('three'))
    asyncio.run(first_chat.chat(tools=[]))

    assert fake_api.messages.calls[0] == [user_message('one')]
    assert fake_api.messages.calls[1] == [user_message('two')]
    # first chat's history survived the second chat's turn and holds only its own answer
    assert fake_api.messages.calls[2] == [
        user_message('one'),
        {'role': 'assistant', 'content': fake_response('answer 1').content},
        user_message('three'),
    ]
    assert [kw['system'] for kw in fake_api.messages.kwargs] == ['system 1', 'system 2', 'system 1']
