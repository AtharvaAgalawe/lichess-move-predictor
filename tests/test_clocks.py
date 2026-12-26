from move_predictor.clocks import parse_simple_time_control, start_clock_for_move


def test_first_move_starts_at_base_time() -> None:
    state = start_clock_for_move(None, 2695.0, base_s=2700.0, increment_s=30.0)
    assert state.start_s == 2700.0
    assert state.think_s == 5.0
    assert state.valid


def test_next_move_adds_increment_to_previous_post_clock() -> None:
    # Ladder Legends sample: 45+30, after move 1 white had 45:00, after move 2 45:23.
    state = start_clock_for_move(2700.0, 2723.0, base_s=2700.0, increment_s=30.0)
    assert state.start_s == 2730.0
    assert state.think_s == 7.0
    assert state.valid


def test_no_increment_clock_does_not_grow() -> None:
    state = start_clock_for_move(600.0, 590.0, base_s=600.0, increment_s=0.0)
    assert state.start_s == 600.0
    assert state.think_s == 10.0


def test_post_clock_after_start_is_invalid_not_clipped() -> None:
    # Seen on move 1 in some broadcasts (e.g. 90+30 feeds reporting 90:52).
    state = start_clock_for_move(None, 5452.0, base_s=5400.0, increment_s=30.0)
    assert not state.valid
    assert state.reason == "post_clock_exceeds_start"
    assert state.think_s == -52.0


def test_missing_post_clock_is_invalid() -> None:
    state = start_clock_for_move(100.0, None, base_s=180.0, increment_s=2.0)
    assert not state.valid
    assert state.reason == "missing_post_clock"


def test_parse_simple_time_controls() -> None:
    assert parse_simple_time_control("15+10") == (900, 10)
    assert parse_simple_time_control("90+30") == (5400, 30)
    assert parse_simple_time_control("2700+30") == (2700, 30)
    assert parse_simple_time_control("3+2") == (180, 2)
    assert parse_simple_time_control("40/7200:0+10") is None
    assert parse_simple_time_control(None) is None
