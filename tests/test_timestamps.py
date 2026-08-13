import pytest

from framesentinel.utils.timestamps import format_timestamp, parse_timestamp


@pytest.mark.parametrize("value, formatted", [
    (0, "00:00:00.000"), (1, "00:00:00.001"),
    (3_723_520, "01:02:03.520"), (90_061_007, "25:01:01.007"),
])
def test_timestamp_round_trip(value, formatted):
    assert format_timestamp(value) == formatted
    assert parse_timestamp(formatted) == value


def test_invalid_timestamp_rejected():
    with pytest.raises(ValueError):
        parse_timestamp("00:60:00.000")

