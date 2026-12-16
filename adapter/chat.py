from anthropic.types import MessageParam, Message, AssistantMessageParam, UserMessageParam

from adapter.client import AnthropicClient
from adapter.config import SYSTEM_PROMPT


class Chat:
    def __init__(self, client: AnthropicClient, system_prompt: str = SYSTEM_PROMPT):
        self._client = client
        self._messages: list[MessageParam] = []
        self._system_prompt = system_prompt

    async def chat(self, message: UserMessageParam) -> Message:
        if message['role'] != 'user':
            raise ValueError('Invalid message role')

        answer = await self._client.make_turn(messages=[*self._messages, message], system_prompt=self._system_prompt)
        self._messages.append(message)
        self._messages.append(AssistantMessageParam(role='assistant', content=answer.content))
        return answer

    def clear(self) -> None:
        self._messages = []
