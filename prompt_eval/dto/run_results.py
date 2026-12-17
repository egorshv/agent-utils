from pydantic import BaseModel

from prompt_eval.dto.eval_cases import EvalCaseDTO


class RunResultDTO(BaseModel):
    eval_case: EvalCaseDTO
    model_output: str
