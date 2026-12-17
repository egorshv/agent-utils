from typing import AsyncIterator

from anthropic import AsyncAnthropic
from anthropic.lib.streaming import MessageStreamEvent
from anthropic.types import MessageParam, Message, ParsedMessage
from pydantic import BaseModel, ValidationError

from adapter.config import SYSTEM_PROMPT
from adapter.errors import StructuredOutputError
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

    async def parse(
            self,
            messages: list[MessageParam],
            output_format: type[BaseModel],
            system_prompt: str = SYSTEM_PROMPT,
    ) -> ParsedMessage:
        self._validate_messages(messages)
        try:
            return await self._parse(messages=messages, output_format=output_format, system=system_prompt)
        except ValidationError as e:
            raise StructuredOutputError() from e

    async def make_turn(self, messages: list[MessageParam], system_prompt: str = SYSTEM_PROMPT) -> Message:
        self._validate_messages(messages)
        return await self._call(system=system_prompt, messages=messages)

    def make_turn_with_streaming(
            self,
            messages: list[MessageParam],
            system_prompt: str = SYSTEM_PROMPT
    ) -> AsyncIterator[MessageStreamEvent]:
        self._validate_messages(messages)
        return self._stream(system=system_prompt, messages=messages)

    async def _call(self, **kwargs) -> Message:
        return await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            **kwargs
        )

    async def _parse(self, **kwargs) -> ParsedMessage:
        return await self._client.messages.parse(
            model=self._model,
            max_tokens=self._max_tokens,
            **kwargs
        )

    async def _stream(self, **kwargs) -> AsyncIterator[MessageStreamEvent]:
        async with self._client.messages.stream(
                model=self._model,
                max_tokens=self._max_tokens,
                **kwargs
        ) as stream:
            async for event in stream:
                yield event

    @staticmethod
    def _validate_messages(messages: list[MessageParam]) -> None:
        if not messages:
            raise ValueError('Invalid messages')
