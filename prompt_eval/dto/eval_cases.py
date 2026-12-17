from pydantic import BaseModel, Field


class EvalCaseDTO(BaseModel):
    task: str = Field(description='Exact input passed to the evaluated prompt, as a real user would write it.')
    solution_criteria: list[str] = Field(
        description='Concrete, independently checkable requirements for a good response.'
    )


class EvalCasesDTO(BaseModel):
    tests: list[EvalCaseDTO]
