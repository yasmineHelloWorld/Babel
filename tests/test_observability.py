import json
import logging

from backend.observability import (
    JsonFormatter,
    bind_request_id,
    new_request_id,
    redact,
    reset_request_id,
)


def test_redact_mapping_and_text():
    payload = {
        "password": "hunter2",
        "nested": {"api_key": "abc", "safe": "visible"},
        "items": [{"token": "xyz"}],
        "message": "authorization=Bearer abc123 done",
    }
    cleaned = redact(payload)
    assert cleaned["password"] == "***REDACTED***"
    assert cleaned["nested"]["api_key"] == "***REDACTED***"
    assert cleaned["nested"]["safe"] == "visible"
    assert cleaned["items"][0]["token"] == "***REDACTED***"
    assert "abc123" not in cleaned["message"]


def test_json_formatter_contains_request_context():
    _, token = bind_request_id("request-123")
    try:
        record = logging.LogRecord(
            name="babel.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello token=secret",
            args=(),
            exc_info=None,
        )
        payload = json.loads(JsonFormatter().format(record))
        assert payload["level"] == "INFO"
        assert payload["request_id"] == "request-123"
        assert payload["service"] == "babel-backend"
        assert "secret" not in payload["message"]
    finally:
        reset_request_id(token)


def test_request_id_is_sanitized():
    assert new_request_id("bad value<script>") == "badvaluescript"
    assert new_request_id("") != ""
