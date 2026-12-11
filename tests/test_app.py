import pytest

from app import describe_time


@pytest.mark.parametrize(
    ("seconds", "limit", "expected"),
    [
        (0.0046, 5, "answered in 0.005 s, within the 5 s limit"),
        (4.999, 5, "answered in 4.999 s, within the 5 s limit"),
        (5.0, 5, "answered in 5.000 s, over the 5 s limit"),
        (6.25, 5, "answered in 6.250 s, over the 5 s limit"),
    ],
)
def test_time_limit_is_shown_with_each_answer(seconds, limit, expected):
    assert describe_time(seconds, limit) == expected
