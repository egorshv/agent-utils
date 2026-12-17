import pytest

from adapter.adapter import AnthropicAdapter
from chat.chat import Chat


@pytest.fixture
def system_prompt() -> str:
    return 'test prompt'


@pytest.fixture
def chat(client: AnthropicAdapter, system_prompt: str) -> Chat:
    return Chat(adapter=client, system_prompt=system_prompt)
