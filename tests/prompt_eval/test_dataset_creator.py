import asyncio

import pytest

from errors import StructuredOutputError
from prompt_eval.dto.eval_cases import EvalCasesDTO
from prompt_eval.errors import EvalCasesGenerationError
from prompt_eval.prompts import DATASET_CREATION_SYSTEM_PROMPT


def test_returns_parsed_cases_and_sends_request(dataset_creator, fake_api, eval_cases, fake_parsed_response,
                                                evaluating_prompt):
    """One user message with the prompt and count; system prompt and schema reach `messages.parse`."""
    cases = eval_cases(3)
    fake_api.messages.script = [fake_parsed_response(cases)]

    result = asyncio.run(dataset_creator.create_dataset(evaluating_prompt, test_case_count=3))

    assert result == cases
    assert fake_api.messages.parse_calls == 1
    [kwargs] = fake_api.messages.kwargs
    assert kwargs['system'] == DATASET_CREATION_SYSTEM_PROMPT
    assert kwargs['output_format'] is EvalCasesDTO
    [[message]] = fake_api.messages.calls
    assert message['role'] == 'user'
    assert f'<prompt_to_evaluate>\n{evaluating_prompt}\n</prompt_to_evaluate>' in message['content']
    assert 'Create 3 test cases' in message['content']


@pytest.mark.parametrize('evaluating_prompt', ['Reply as {"name": "..."} for {user}'])
def test_braces_in_evaluating_prompt_are_kept(dataset_creator, fake_api, eval_cases, fake_parsed_response,
                                              evaluating_prompt):
    """Braces in the evaluated prompt are data, not .format placeholders."""
    fake_api.messages.script = [fake_parsed_response(eval_cases(1))]

    asyncio.run(dataset_creator.create_dataset(evaluating_prompt, test_case_count=1))

    assert evaluating_prompt in fake_api.messages.calls[0][0]['content']


def test_invalid_model_output_is_wrapped(dataset_creator, fake_api, validation_error, evaluating_prompt):
    """Output not matching the schema -> EvalCasesGenerationError caused by StructuredOutputError."""
    fake_api.messages.script = [validation_error]

    with pytest.raises(EvalCasesGenerationError) as exc_info:
        asyncio.run(dataset_creator.create_dataset(evaluating_prompt, test_case_count=3))

    assert isinstance(exc_info.value.__cause__, StructuredOutputError)
