import asyncio

import httpx2
import pytest
from anthropic import APIConnectionError

from prompt_eval.errors import EvalCasesGenerationError


def test_runs_every_case_and_grades_outputs(entrypoint, fake_api, eval_cases, scoring, fake_parsed_response,
                                            fake_text_response, evaluating_prompt):
    """Dataset -> one run per case -> each output graded; calls go parse, create x N, parse x N."""
    fake_api.messages.script = [
        fake_parsed_response(eval_cases(2)),
        fake_text_response('output 0'),
        fake_text_response('output 1'),
        fake_parsed_response(scoring(6)),
        fake_parsed_response(scoring(8)),
    ]

    result = asyncio.run(entrypoint.eval_prompt(evaluating_prompt))

    assert [g.model_output for g in result.grade_results] == ['output 0', 'output 1']
    assert [g.eval_case.task for g in result.grade_results] == ['task 0', 'task 1']
    assert result.average_score == 7
    assert result.failed_results == []


def test_case_run_uses_prompt_as_system_and_task_as_input(entrypoint, fake_api, eval_cases, scoring,
                                                          fake_parsed_response, fake_text_response,
                                                          evaluating_prompt):
    """Evaluated prompt goes to `system`; the user message is the bare task, criteria stay hidden."""
    fake_api.messages.script = [
        fake_parsed_response(eval_cases(1)),
        fake_text_response('output 0'),
        fake_parsed_response(scoring(7)),
    ]

    asyncio.run(entrypoint.eval_prompt(evaluating_prompt))

    run_kwargs, run_messages = fake_api.messages.kwargs[1], fake_api.messages.calls[1]
    assert run_kwargs['system'] == evaluating_prompt
    assert run_messages == [{'role': 'user', 'content': 'task 0'}]


def test_failed_case_run_is_skipped(entrypoint, fake_api, eval_cases, scoring, fake_parsed_response,
                                    fake_text_response, evaluating_prompt):
    """API error on one case -> the rest are still graded."""
    fake_api.messages.script = [
        fake_parsed_response(eval_cases(2)),
        APIConnectionError(request=httpx2.Request('POST', 'https://api.anthropic.com')),
        fake_text_response('output 1'),
        fake_parsed_response(scoring(9)),
    ]

    result = asyncio.run(entrypoint.eval_prompt(evaluating_prompt))

    assert [g.eval_case.task for g in result.grade_results] == ['task 1']
    assert result.average_score == 9


def test_dataset_error_stops_pipeline(entrypoint, fake_api, validation_error, evaluating_prompt):
    """Dataset generation fails -> error propagates, no case is run."""
    fake_api.messages.script = [validation_error]

    with pytest.raises(EvalCasesGenerationError):
        asyncio.run(entrypoint.eval_prompt(evaluating_prompt))

    assert len(fake_api.messages.calls) == 1
