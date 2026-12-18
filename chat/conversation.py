from anthropic.types import UserMessageParam, MessageParam

from chat.chat import Chat
from config import MAX_CONVERSATION_ITER
from errors import ConversationLimitError
from tool_use.registry import ToolUseRegistry
from tool_use.runner import ToolUseRunner


class Conversation:
    def __init__(
            self,
            chat: Chat,
            registry: ToolUseRegistry,
    ):
        self._chat = chat
        self._tool_registry = registry
        self._tool_runner = ToolUseRunner(registry)

    async def start(self, messages: list[UserMessageParam]) -> list[MessageParam]:
        self._chat.init_messages(messages)
        for _ in range(MAX_CONVERSATION_ITER):
            response = await self._chat.chat(
                tools=self._tool_registry.get_schemas(),
            )
            if response.stop_reason != 'tool_use':
                return self._chat.get_messages()

            tool_use_blocks = [content for content in response.content if content.type == 'tool_use']
            results = await self._tool_runner.bulk_run_tools(tool_use_blocks)
            self._chat.add_tool_results(results)

        raise ConversationLimitError(f'No final answer after {MAX_CONVERSATION_ITER} model calls')
