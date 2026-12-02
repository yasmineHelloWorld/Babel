import pytest

from backend.validation import (
    CommandValidationError,
    EvolveCommand,
    JudgeAnswerCommand,
    ResetCommand,
    SkipCommand,
    WhisperCommand,
    parse_command,
)


def parse(payload: str):
    return parse_command(payload, max_bytes=1024, max_skip_steps=100)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ('{"cmd":"whisper"}', WhisperCommand),
        ('{"cmd":"evolve","on":true}', EvolveCommand),
        ('{"cmd":"skip","n":10}', SkipCommand),
        ('{"cmd":"judge_answer","index":3}', JudgeAnswerCommand),
        ('{"cmd":"reset","seed":7}', ResetCommand),
    ],
)
def test_valid_commands(payload, expected):
    assert isinstance(parse(payload), expected)


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ("{bad json", "invalid_json"),
        ('["whisper"]', "invalid_command"),
        ('{"cmd":"whisper","extra":1}', "invalid_command"),
        ('{"cmd":"unknown"}', "invalid_command"),
        ('{"cmd":"skip","n":null}', "invalid_command"),
        ('{"cmd":"skip","n":0}', "invalid_command"),
        ('{"cmd":"skip","n":101}', "invalid_command"),
        ('{"cmd":"skip","n":1.5}', "invalid_command"),
        ('{"cmd":"skip","n":true}', "invalid_command"),
        ('{"cmd":"evolve","on":1}', "invalid_command"),
        ('{"cmd":"judge_answer","index":4}', "invalid_command"),
        ('{"cmd":"reset","seed":-1}', "invalid_command"),
    ],
)
def test_invalid_commands(payload, code):
    with pytest.raises(CommandValidationError) as exc_info:
        parse(payload)
    assert exc_info.value.code == code


def test_oversized_text_is_rejected():
    payload = '{"cmd":"whisper"}'
    with pytest.raises(CommandValidationError) as exc_info:
        parse_command(payload, max_bytes=5, max_skip_steps=100)
    assert exc_info.value.code == "message_too_large"


def test_oversized_bytes_are_rejected():
    with pytest.raises(CommandValidationError) as exc_info:
        parse_command(b'{"cmd":"whisper"}', max_bytes=5, max_skip_steps=100)
    assert exc_info.value.code == "message_too_large"


def test_invalid_utf8_is_rejected():
    with pytest.raises(CommandValidationError) as exc_info:
        parse_command(b"\xff\xfe", max_bytes=1024, max_skip_steps=100)
    assert exc_info.value.code == "invalid_utf8"
