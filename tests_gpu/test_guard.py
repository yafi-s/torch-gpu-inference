from types import SimpleNamespace

import pytest

from bench.guard import reason


@pytest.mark.parametrize(
    "row,expected",
    [
        ((5, 70, 1000, 2000), None),
        ((5, 70, 1000, None), None),
        ((5, 70, 1000, 716), "commit headroom"),
        ((5, 70, 458, 2000), "device headroom"),
        ((5, 86, 1000, 2000), "temperature threshold"),
        ((900, 70, 1000, 2000), "time limit"),
    ],
)
def test_monitor_decision(row, expected):
    policy = SimpleNamespace(seconds=900, max_temp=86, min_device_mib=480, min_commit_mib=740)
    assert reason(*row, policy) == expected
