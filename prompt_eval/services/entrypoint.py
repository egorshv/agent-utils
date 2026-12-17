import asyncio

from anthropic.types import UserMessageParam

from adapter.adapter import AnthropicAdapter
from prompt_eval.dto.eval_cases import EvalCaseDTO, EvalCasesDTO
from prompt_eval.dto.grade_results import PromptEvaluationResultsDTO
from prompt_eval.dto.run_results import RunResultDTO
from prompt_eval.services.dataset_creator import DatasetCreator
from prompt_eval.services.grader import PromptResultsModelGrader


class PromptEvaluationEntrypoint:
    def __init__(
            self,
            adapter: AnthropicAdapter,
            dataset_creator: DatasetCreator,
            grader: PromptResultsModelGrader
    ):
        self._adapter = adapter
        self._dataset_creator = dataset_creator
        self._grader = grader

    async def eval_prompt(self, prompt: str) -> PromptEvaluationResultsDTO:
        eval_cases = await self._dataset_creator.create_dataset(prompt)
        run_results = await self._run_cases(eval_cases, prompt)
        return await self._grader.grade_results(run_results)

    async def _run_cases(self, eval_cases: EvalCasesDTO, prompt: str) -> list[RunResultDTO]:
        outcomes = await asyncio.gather(
            *(self._resolve_case(case, prompt) for case in eval_cases.tests),
            return_exceptions=True,
        )

        results = self._parse_outcomes(outcomes)
        return results


    async def _resolve_case(self, eval_case: EvalCaseDTO, prompt: str) -> RunResultDTO:
        model_response = await self._adapter.make_turn(
            messages=[
                UserMessageParam(
                    role='user',
                    content=eval_case.task,
                ),
            ],
            system_prompt=prompt,
        )

        output = '\n'.join(m.text for m in model_response.content if m.type == 'text')
        return RunResultDTO(
            model_output=output,
            eval_case=eval_case,
        )

    @staticmethod
    def _parse_outcomes(outcomes: list[Exception | RunResultDTO]) -> list[RunResultDTO]:
        return [outcome for outcome in outcomes if isinstance(outcome, RunResultDTO)]


