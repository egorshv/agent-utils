from typing import Callable

from anthropic.types import ToolParam


class ToolUseRegistry:
    def __init__(self):
        self._registry = {}

    def get_schemas(self) -> list[ToolParam]:
        return [
            ToolParam(
                name=tool_name,
                description=tool['description'],
                input_schema=tool['schema'],
            ) for tool_name, tool in self._registry.items()
        ]

    def register(
            self,
            tool_name: str,
            description: str,
            tool_schema: dict,
            callback: Callable,
    ) -> None:
        if tool_name in self._registry:
            raise ValueError(f'Tool {tool_name} already registered')

        self._registry[tool_name] = {
            'description': description,
            'schema': tool_schema,
            'callback': callback,
        }

    def get_callback(self, tool_name: str) -> Callable:
        if tool_name not in self._registry:
            raise ValueError(f'Tool {tool_name} not registered')

        return self._registry[tool_name]['callback']
