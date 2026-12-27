import pytest

from scripts.bci_duplex.frames76 import HEADER, review


def sample(change=None, n=10000):
    for i in range(n):
        end = i * 10000
        row = dict(
            zip(
                HEADER,
                map(
                    str,
                    ["clock", i, end, 100, i, i, end, end + 2000, 0, i, i, end + 20, end + 2020, 0],
                ),
                strict=True,
            )
        )
        if change and i == 5:
            row.update(change)
        yield row


def test_clean():
    result = review(sample())
    assert result["timing_screen"] and not result["physical_test_ready"]
    assert result["peak_skew_bound_ns"] == 220
    assert result["peak_delivery_bound_ns"] == 2200


@pytest.mark.parametrize(
    "key,value,fault",
    [
        ("frame_A", "4", "frame_sequence"),
        ("reference_ns", "52000", "reference_drift"),
        ("end_ns_B", "100", "clock_reset"),
        ("delivery_ns_A", "54801", "delivery_window"),
        ("trigger_B", "3", "unmatched_trigger"),
        ("clipped_B", "1", "clipped"),
        ("clock_id", "other", "clock_change"),
    ],
)
def test_fault(key, value, fault):
    assert fault in review(sample({key: value}, 10))["errors"]


def test_unresolved():
    result = review(sample({"delivery_ns_A": ""}))
    assert not result["timing_screen"] and result["peak_delivery_bound_ns"] is None
    assert "block_length" in review(sample(n=9999))["errors"]
