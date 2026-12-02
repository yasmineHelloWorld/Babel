import pytest

from backend.config import Settings, get_settings, reset_settings_cache


@pytest.fixture(autouse=True)
def clear_settings_cache():
    reset_settings_cache()
    yield
    reset_settings_cache()


def test_defaults_are_valid(monkeypatch):
    for name in (
        "BABEL_ENV",
        "BABEL_PORT",
        "BABEL_MAX_WS_MESSAGE_BYTES",
        "BABEL_MAX_SKIP_STEPS",
        "BABEL_ALLOWED_ORIGINS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BABEL_ENV", "test")
    settings = get_settings()
    assert settings.environment == "test"
    assert settings.port == 8000
    assert settings.host == "127.0.0.1"
    assert settings.allowed_origins == ()
    settings.validate()


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("BABEL_ENV", "production")
    monkeypatch.setenv("BABEL_PORT", "9000")
    monkeypatch.setenv("BABEL_JSON_LOGS", "false")
    monkeypatch.setenv("BABEL_ALLOWED_ORIGINS", "https://one.example, https://two.example")
    settings = get_settings()
    assert settings.is_production
    assert settings.port == 9000
    assert settings.json_logs is False
    assert settings.allowed_origins == ("https://one.example", "https://two.example")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("BABEL_ENV", "qa"),
        ("BABEL_PORT", "0"),
        ("BABEL_PORT", "not-a-number"),
        ("BABEL_MAX_WS_MESSAGE_BYTES", "32"),
        ("BABEL_MAX_SKIP_STEPS", "0"),
        ("BABEL_JSON_LOGS", "maybe"),
    ],
)
def test_invalid_settings_are_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        Settings.from_env()


def test_cache_can_be_cleared(monkeypatch):
    monkeypatch.setenv("BABEL_PORT", "8100")
    assert get_settings().port == 8100
    monkeypatch.setenv("BABEL_PORT", "8200")
    assert get_settings().port == 8100
    reset_settings_cache()
    assert get_settings().port == 8200
