from types import SimpleNamespace
from typing import Callable

import pytest
from anthropic.types import TextBlock
from pydantic import BaseModel

from adapter.adapter import AnthropicAdapter
from prompt_eval.services.dataset_creator import DatasetCreator
from prompt_eval.services.entrypoint import PromptEvaluationEntrypoint
from prompt_eval.dto.eval_cases import EvalCaseDTO, EvalCasesDTO
from prompt_eval.dto.grade_results import ModelScoringDTO
from prompt_eval.dto.run_results import RunResultDTO
from prompt_eval.services.grader import PromptResultsModelGrader


@pytest.fixture
def eval_cases() -> Callable[[int], EvalCasesDTO]:
    """Factory: `eval_cases(3)` -> dataset with 3 distinct cases."""
    return lambda count: EvalCasesDTO(tests=[
        EvalCaseDTO(task=f'task {i}', solution_criteria=[f'criteria {i}']) for i in range(count)
    ])


@pytest.fixture
def fake_parsed_response() -> Callable[[BaseModel | None], SimpleNamespace]:
    """Factory: item for `fake_api.messages.script`; prompt_eval reads only `.parsed_output`."""
    return lambda parsed: SimpleNamespace(parsed_output=parsed)


@pytest.fixture
def evaluating_prompt() -> str:
    return 'Summarize the text'


@pytest.fixture
def dataset_creator(client: AnthropicAdapter) -> DatasetCreator:
    return DatasetCreator(adapter=client)


@pytest.fixture
def run_result() -> Callable[[str], RunResultDTO]:
    """Factory: `run_result('t')` -> run of case 't' with output 'output for t'."""
    return lambda task: RunResultDTO(
        eval_case=EvalCaseDTO(task=task, solution_criteria=[f'{task} criteria 1', f'{task} criteria 2']),
        model_output=f'output for {task}',
    )


@pytest.fixture
def scoring() -> Callable[[float], ModelScoringDTO]:
    """Factory: `scoring(7)` -> grader model answer with that score."""
    return lambda score: ModelScoringDTO(reasoning='reasoning', score=score)


@pytest.fixture
def grader(client: AnthropicAdapter) -> PromptResultsModelGrader:
    return PromptResultsModelGrader(adapter=client)


@pytest.fixture
def fake_text_response() -> Callable[[str], SimpleNamespace]:
    """Factory: `make_turn` answer; entrypoint reads `.content[i].type/.text`, so blocks are real `TextBlock`s."""
    return lambda text: SimpleNamespace(content=[TextBlock(type='text', text=text)])


@pytest.fixture
def entrypoint(client: AnthropicAdapter, dataset_creator: DatasetCreator,
               grader: PromptResultsModelGrader) -> PromptEvaluationEntrypoint:
    return PromptEvaluationEntrypoint(adapter=client, dataset_creator=dataset_creator, grader=grader)
