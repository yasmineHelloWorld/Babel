import pytest

from backend.rate_limit import SlidingWindowRateLimiter


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_rejects_after_limit():
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(2, 10, clock=clock)
    assert limiter.allow() == (True, 0.0)
    assert limiter.allow() == (True, 0.0)
    allowed, retry_after = limiter.allow()
    assert not allowed
    assert retry_after == pytest.approx(10.0)


def test_window_slides():
    clock = FakeClock()
    limiter = SlidingWindowRateLimiter(2, 10, clock=clock)
    limiter.allow()
    clock.advance(4)
    limiter.allow()
    clock.advance(5.9)
    allowed, retry_after = limiter.allow()
    assert not allowed
    assert retry_after == pytest.approx(0.1)
    clock.advance(0.1)
    assert limiter.allow() == (True, 0.0)


@pytest.mark.parametrize(
    ("max_events", "window_seconds"),
    [(0, 1), (1, 0), (1, -1)],
)
def test_invalid_limits(max_events, window_seconds):
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(max_events, window_seconds)
