from anthropic.types import MessageParam, Message, AssistantMessageParam, UserMessageParam, ToolUnionParam, \
    ToolResultBlockParam
from adapter.adapter import AnthropicAdapter


class Chat:
    def __init__(self, adapter: AnthropicAdapter, system_prompt: str):
        self._adapter = adapter
        self._system_prompt = system_prompt
        self._messages: list[MessageParam] = []

    def init_messages(self, messages: list[MessageParam]) -> None:
        self._messages = list(messages)

    def get_messages(self) -> list[MessageParam]:
        return list(self._messages)

    def clear_messages(self) -> None:
        self._messages = []

    def add_assistant_message(self, message: AssistantMessageParam) -> None:
        self._messages.append(message)

    def add_user_message(self, message: UserMessageParam) -> None:
        self._messages.append(message)

    def add_tool_results(self, results: list[ToolResultBlockParam]) -> None:
        self.add_user_message(UserMessageParam(content=results, role='user'))

    async def chat(self, tools: list[ToolUnionParam]) -> Message:
        answer = await self._adapter.make_turn(
            messages=self._messages,
            system_prompt=self._system_prompt,
            tools=tools,
        )
        self.add_assistant_message(AssistantMessageParam(role='assistant', content=answer.content))
        return answer
