from anthropic.types import UserMessageParam

from adapter.adapter import AnthropicAdapter
from errors import StructuredOutputError
from prompt_eval.dto.eval_cases import EvalCasesDTO
from prompt_eval.errors import EvalCasesGenerationError
from prompt_eval.prompts import DATASET_CREATION_PROMPT, DATASET_CREATION_SYSTEM_PROMPT


class DatasetCreator:
    def __init__(self, evaluating_prompt: str, adapter: AnthropicAdapter):
        self._evaluating_prompt = evaluating_prompt
        self._adapter = adapter

    async def create_dataset(self, test_case_count: int = 10) -> EvalCasesDTO:
        try:
            test_cases = await self._run_generation(test_case_count)
        except StructuredOutputError as e:
            raise EvalCasesGenerationError() from e
        return test_cases

    async def _run_generation(self, test_case_count: int = 10) -> EvalCasesDTO:
        model_response = await self._adapter.parse(
            messages=[
                UserMessageParam(
                    role='user',
                    content=self._get_dataset_creation_prompt(test_case_count),
                )
            ],
            system_prompt=DATASET_CREATION_SYSTEM_PROMPT,
            output_format=EvalCasesDTO
        )
        if model_response is None:
            raise EvalCasesGenerationError()
        return model_response.parsed_output

    def _get_dataset_creation_prompt(self, test_case_count: int) -> str:
        return DATASET_CREATION_PROMPT.format(
            evaluating_prompt=self._evaluating_prompt,
            test_case_count=test_case_count
        )
