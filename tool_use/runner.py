import inspect
import json
from asyncio import TaskGroup

from anthropic.types import ToolUseBlock, ToolResultBlockParam

from tool_use.registry import ToolUseRegistry


class ToolUseRunner:
    def __init__(self, registry: ToolUseRegistry):
        self._registry = registry

    async def bulk_run_tools(self, blocks: list[ToolUseBlock]) -> list[ToolResultBlockParam]:
        async with TaskGroup() as group:
            tasks = [group.create_task(self._call_tool(b)) for b in blocks]

        results = [t.result() for t in tasks]
        return results

    async def _call_tool(self, block: ToolUseBlock) -> ToolResultBlockParam:
        try:
            result = self._registry.get_callback(block.name)(block.input)
            if inspect.isawaitable(result):
                result = await result
            content = result if isinstance(result, str) else json.dumps(result)
            is_error = False
        except Exception as e:
            is_error = True
            content = f'Failed to run tool {block.name}: {e}'

        return ToolResultBlockParam(
            tool_use_id=block.id,
            content=content,
            is_error=is_error,
            type='tool_result',
        )
