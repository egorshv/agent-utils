from types import SimpleNamespace
from typing import Callable

import pytest

from adapter.adapter import AnthropicAdapter
from prompt_eval.dataset_creator import DatasetCreator
from prompt_eval.dto.eval_cases import EvalCaseDTO, EvalCasesDTO


@pytest.fixture
def eval_cases() -> Callable[[int], EvalCasesDTO]:
    """Factory: `eval_cases(3)` -> dataset with 3 distinct cases."""
    return lambda count: EvalCasesDTO(tests=[
        EvalCaseDTO(task=f'task {i}', solution_criteria=[f'criteria {i}']) for i in range(count)
    ])


@pytest.fixture
def fake_parsed_response() -> Callable[[EvalCasesDTO], SimpleNamespace]:
    """Factory: item for `fake_api.messages.script`; DatasetCreator reads only `.parsed_output`."""
    return lambda parsed: SimpleNamespace(parsed_output=parsed)


@pytest.fixture
def evaluating_prompt() -> str:
    return 'Summarize the text'


@pytest.fixture
def dataset_creator(client: AnthropicAdapter, evaluating_prompt: str) -> DatasetCreator:
    return DatasetCreator(evaluating_prompt=evaluating_prompt, adapter=client)
