"""Strict validation for untrusted WebSocket frames."""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, TypeAdapter


class CommandValidationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class _Command(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WhisperCommand(_Command):
    cmd: Literal["whisper"]


class EvolveCommand(_Command):
    cmd: Literal["evolve"]
    on: StrictBool = False


class SkipCommand(_Command):
    cmd: Literal["skip"]
    n: StrictInt = Field(default=25, ge=1)


class JudgeStartCommand(_Command):
    cmd: Literal["judge_start"]


class JudgeAnswerCommand(_Command):
    cmd: Literal["judge_answer"]
    index: StrictInt = Field(ge=0, le=3)


class ResetCommand(_Command):
    cmd: Literal["reset"]
    seed: StrictInt = Field(default=42, ge=0, le=2**31 - 1)


Command = Annotated[
    WhisperCommand
    | EvolveCommand
    | SkipCommand
    | JudgeStartCommand
    | JudgeAnswerCommand
    | ResetCommand,
    Field(discriminator="cmd"),
]
_COMMAND_ADAPTER: TypeAdapter[Command] = TypeAdapter(Command)


def parse_command(raw: str | bytes, *, max_bytes: int, max_skip_steps: int) -> Command:
    if isinstance(raw, bytes):
        if len(raw) > max_bytes:
            raise CommandValidationError("message_too_large", f"payload exceeds {max_bytes} bytes")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CommandValidationError("invalid_utf8", "payload is not UTF-8") from exc
    else:
        text = raw
        if len(text.encode("utf-8")) > max_bytes:
            raise CommandValidationError("message_too_large", f"payload exceeds {max_bytes} bytes")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CommandValidationError("invalid_json", "frame is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise CommandValidationError("invalid_command", "command must be a JSON object")
    try:
        command = _COMMAND_ADAPTER.validate_python(payload)
    except Exception as exc:
        raise CommandValidationError("invalid_command", f"invalid command payload: {exc}") from exc
    if isinstance(command, SkipCommand) and command.n > max_skip_steps:
        raise CommandValidationError("invalid_command", f"n must be <= {max_skip_steps}")
    return command
