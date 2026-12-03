from unittest.mock import MagicMock
import numpy as np
import pytest

from vehicle_detection import (
    LineCrossingCounter,
    classify_vehicle_color,
    save_vehicle_event,
)


def make_solid_frame(bgr_color, width=100, height=100):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = bgr_color
    return frame


@pytest.mark.parametrize(
    "bgr,expected",
    [
        ((20, 20, 220), "Red"),
        ((220, 40, 20), "Blue"),
        ((245, 245, 245), "White"),
        ((15, 15, 15), "Black"),
        ((170, 170, 170), "Silver"),
        ((95, 95, 95), "Grey"),
        ((20, 200, 40), "Other"),
    ],
)
def test_classify_vehicle_color(bgr, expected):
    frame = make_solid_frame(bgr)
    assert classify_vehicle_color(frame, (0, 0, 100, 100)) == expected


def test_classify_vehicle_color_tiny_bbox():
    frame = make_solid_frame((0, 0, 255), width=20, height=20)
    assert classify_vehicle_color(frame, (0, 0, 1, 1)) == "Other"


def test_line_crossing_horizontal_entry_exit_and_dedup():
    counter = LineCrossingCounter(line_position=0.5, orientation="horizontal")
    shape = (200, 100, 3)  # line at y = 100

    # First observation never counts
    assert counter.update(1, (10, 70, 50, 90), shape) is None  # cy = 80
    # Cross downward -> Entry
    assert counter.update(1, (10, 100, 50, 120), shape) == "Entry"  # cy = 110
    # Crossing back must not duplicate count
    assert counter.update(1, (10, 70, 50, 90), shape) is None
    assert counter.entry_count == 1
    assert counter.exit_count == 0

    # Vehicle 2 crosses upward -> Exit
    assert counter.update(2, (10, 110, 50, 130), shape) is None  # cy = 120
    assert counter.update(2, (10, 70, 50, 90), shape) == "Exit"  # cy = 80
    assert counter.exit_count == 1
    assert counter.counted_ids == {1, 2}


def test_line_crossing_vertical():
    counter = LineCrossingCounter(line_position=0.5, orientation="vertical")
    shape = (100, 200, 3)  # line at x = 100

    assert counter.update(5, (70, 10, 90, 50), shape) is None  # cx = 80
    assert counter.update(5, (100, 10, 120, 50), shape) == "Entry"  # cx = 110
    assert counter.entry_count == 1


def test_line_counter_validation():
    with pytest.raises(ValueError):
        LineCrossingCounter(line_position=1.2)
    with pytest.raises(ValueError):
        LineCrossingCounter(orientation="diagonal")


def test_save_vehicle_event_executes_insert_and_commits():
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value

    save_vehicle_event(conn, 42, "car", "Blue", "Entry")

    cursor.execute.assert_called_once()
    sql, params = cursor.execute.call_args[0]
    assert "INSERT INTO vehicle_events" in sql
    assert params == (42, "car", "Blue", "Entry")
    conn.commit.assert_called_once()
