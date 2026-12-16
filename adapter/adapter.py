from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, Message

from adapter.config import SYSTEM_PROMPT
from adapter.meta import SupportedModels


class AnthropicAdapter:
    def __init__(
            self,
            model: SupportedModels,
            max_tokens: int,
            client: AsyncAnthropic | None = None,
    ):
        self._model = model
        self._max_tokens = max_tokens
        self._client = client or AsyncAnthropic()

    async def make_turn(self, messages: list[MessageParam], system_prompt: str = SYSTEM_PROMPT) -> Message:
        if len(messages) == 0:
            raise ValueError('Invalid messages')

        return await self._client.messages.create(
            system=system_prompt,
            model=self._model,
            max_tokens=self._max_tokens,
            messages=messages,
        )
