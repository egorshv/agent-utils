from pydantic import BaseModel

from prompt_eval.dto.eval_cases import EvalCaseDTO
from prompt_eval.dto.run_results import RunResultDTO

class ModelScoringDTO(BaseModel):
    reasoning: str
    score: float


class GradeResultDTO(BaseModel):
    eval_case: EvalCaseDTO
    model_output: str
    model_scoring: ModelScoringDTO


class PromptEvaluationResultsDTO(BaseModel):
    grade_results: list[GradeResultDTO]
    failed_results: list[RunResultDTO]
    average_score: float
