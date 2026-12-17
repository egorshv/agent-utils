import asyncio
from statistics import mean

from anthropic import APIError
from anthropic.types import UserMessageParam

from adapter.adapter import AnthropicAdapter
from errors import StructuredOutputError
from prompt_eval.dto.grade_results import PromptEvaluationResultsDTO, GradeResultDTO, ModelScoringDTO
from prompt_eval.dto.run_results import RunResultDTO
from prompt_eval.errors import ModelScoringGenerationError
from prompt_eval.prompts import GRADING_PROMPT, GRADING_SYSTEM_PROMPT


_EXPECTED_GRADING_ERRORS = (StructuredOutputError, ModelScoringGenerationError, APIError)


class PromptResultsModelGrader:
    def __init__(self, adapter: AnthropicAdapter):
        self._adapter = adapter

    async def grade_results(self, run_results: list[RunResultDTO]) -> PromptEvaluationResultsDTO:
        if not run_results:
            raise ValueError('Cannot grade empty runs')

        outcomes = await asyncio.gather(
            *(self._evaluate_result(r) for r in run_results),
            return_exceptions=True,
        )
        grades, failed = self._parse_outcomes(run_results, outcomes)

        if not grades:
            raise ModelScoringGenerationError('No results were graded')

        return PromptEvaluationResultsDTO(
            grade_results=grades,
            failed_results=failed,
            average_score=mean(g.model_scoring.score for g in grades),
        )

    async def _evaluate_result(self, run_result: RunResultDTO) -> GradeResultDTO:
        model_response = await self._adapter.parse(
            messages=[
                UserMessageParam(
                    role='user',
                    content=self._get_grading_prompt(run_result),
                ),
            ],
            system_prompt=GRADING_SYSTEM_PROMPT,
            output_format=ModelScoringDTO,
        )

        eval_result = model_response.parsed_output
        self._validate_eval_result(eval_result)
        return GradeResultDTO(
            eval_case=run_result.eval_case,
            model_output=run_result.model_output,
            model_scoring=eval_result,
        )

    @staticmethod
    def _parse_outcomes(
            run_results: list[RunResultDTO],
            outcomes: list[Exception | GradeResultDTO],
    ) -> tuple[list[GradeResultDTO], list[RunResultDTO]]:

        grades: list[GradeResultDTO] = []
        failed: list[RunResultDTO] = []
        for run_result, outcome in zip(run_results, outcomes):
            if isinstance(outcome, _EXPECTED_GRADING_ERRORS):
                failed.append(run_result)
            elif isinstance(outcome, BaseException):
                raise outcome
            else:
                grades.append(outcome)

        return grades, failed

    @staticmethod
    def _validate_eval_result(eval_result: ModelScoringDTO | None) -> None:
        if eval_result is None:
            raise ModelScoringGenerationError('Parsed output is None')

        if 1 <= eval_result.score <= 10:
            return
        raise ModelScoringGenerationError('Invalid score value')

    @staticmethod
    def _get_grading_prompt(run_result: RunResultDTO) -> str:
        return GRADING_PROMPT.format(
            task=run_result.eval_case.task,
            solution_criteria='\n'.join(f'- {c}' for c in run_result.eval_case.solution_criteria),
            model_output=run_result.model_output,
        )
