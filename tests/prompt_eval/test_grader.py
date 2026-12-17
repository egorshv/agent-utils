import asyncio

import pytest

from prompt_eval.dto.grade_results import ModelScoringDTO
from prompt_eval.errors import ModelScoringGenerationError
from prompt_eval.prompts import GRADING_SYSTEM_PROMPT


def test_grades_all_results_and_averages(grader, fake_api, run_result, scoring, fake_parsed_response):
    """Every run is graded; average over all; nothing failed."""
    runs = [run_result('a'), run_result('b')]
    fake_api.messages.script = [fake_parsed_response(scoring(7)), fake_parsed_response(scoring(9))]

    result = asyncio.run(grader.grade_results(runs))

    assert [g.eval_case for g in result.grade_results] == [r.eval_case for r in runs]
    assert result.average_score == 8
    assert result.failed_results == []


def test_sends_grading_request(grader, fake_api, run_result, scoring, fake_parsed_response):
    """Task, criteria as a list and the output go in tags; system prompt and schema reach `messages.parse`."""
    fake_api.messages.script = [fake_parsed_response(scoring(7))]

    asyncio.run(grader.grade_results([run_result('a')]))

    assert fake_api.messages.parse_calls == 1
    [kwargs] = fake_api.messages.kwargs
    assert kwargs['system'] == GRADING_SYSTEM_PROMPT
    assert kwargs['output_format'] is ModelScoringDTO
    content = fake_api.messages.calls[0][0]['content']
    assert '<task>\na\n</task>' in content
    assert '<solution_criteria>\n- a criteria 1\n- a criteria 2\n</solution_criteria>' in content
    assert '<response>\noutput for a\n</response>' in content


@pytest.mark.parametrize('failure', ['validation_error', 'no_parsed_output'])
def test_failed_case_is_reported_not_averaged(grader, fake_api, run_result, scoring, fake_parsed_response,
                                              validation_error, failure):
    """One case fails, the other is kept: average ignores the failed one, which lands in failed_results."""
    runs = [run_result('a'), run_result('b')]
    bad = validation_error if failure == 'validation_error' else fake_parsed_response(None)
    fake_api.messages.script = [bad, fake_parsed_response(scoring(6))]

    result = asyncio.run(grader.grade_results(runs))

    assert [g.eval_case for g in result.grade_results] == [runs[1].eval_case]
    assert result.average_score == 6
    assert result.failed_results == [runs[0]]


def test_all_failed_raises(grader, fake_api, run_result, validation_error):
    """Nothing graded -> no score to report."""
    fake_api.messages.script = [validation_error, validation_error]

    with pytest.raises(ModelScoringGenerationError):
        asyncio.run(grader.grade_results([run_result('a'), run_result('b')]))


def test_unexpected_error_is_not_hidden(grader, fake_api, run_result, scoring, fake_parsed_response):
    """A bug-like error propagates instead of becoming a 'failed case'."""
    fake_api.messages.script = [RuntimeError('bug'), fake_parsed_response(scoring(7))]

    with pytest.raises(RuntimeError):
        asyncio.run(grader.grade_results([run_result('a'), run_result('b')]))
