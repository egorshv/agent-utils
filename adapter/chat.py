from anthropic.types import MessageParam, Message, AssistantMessageParam, UserMessageParam

from adapter.adapter import AnthropicAdapter
from adapter.config import SYSTEM_PROMPT


class Chat:
    def __init__(self, adapter: AnthropicAdapter, system_prompt: str = SYSTEM_PROMPT):
        self._adapter = adapter
        self._messages: list[MessageParam] = []
        self._system_prompt = system_prompt

    async def chat(self, message: UserMessageParam) -> Message:
        if message['role'] != 'user':
            raise ValueError('Invalid message role')

        answer = await self._adapter.make_turn(messages=[*self._messages, message], system_prompt=self._system_prompt)
        self._messages.append(message)
        self._messages.append(AssistantMessageParam(role='assistant', content=answer.content))
        return answer

    def clear(self) -> None:
        self._messages = []
