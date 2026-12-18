from typing import AsyncIterator

from anthropic import AsyncAnthropic, omit
from anthropic.lib.streaming import MessageStreamEvent
from anthropic.types import MessageParam, Message, ParsedMessage, ToolUnionParam
from pydantic import BaseModel, ValidationError

from errors import StructuredOutputError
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
            system_prompt: str | None = None,
            tools: list[ToolUnionParam] | None = None,
    ) -> ParsedMessage:
        self._validate_messages(messages)
        params = dict(
            messages=messages,
            output_format=output_format,
            system=system_prompt or omit,
            tools=tools or omit,
        )
        try:
            return await self._parse(**params)
        except ValidationError as e:
            raise StructuredOutputError() from e

    async def make_turn(
            self,
            messages: list[MessageParam],
            system_prompt: str | None = None,
            tools: list[ToolUnionParam] | None = None,
    ) -> Message:
        params = dict(
            messages=messages,
            system=system_prompt or omit,
            tools=tools or omit,
        )
        self._validate_messages(messages)
        return await self._call(**params)

    def make_turn_with_streaming(
            self,
            messages: list[MessageParam],
            system_prompt: str | None = None,
            tools: list[ToolUnionParam] | None = None,
    ) -> AsyncIterator[MessageStreamEvent]:
        params = dict(
            messages=messages,
            system=system_prompt or omit,
            tools=tools or omit,
        )
        self._validate_messages(messages)
        return self._stream(**params)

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
