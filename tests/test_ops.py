import numpy as np
import pytest

from backend.ops import REGISTRY, active_length, get, is_monotonic, schemas
from backend.pipeline import apply_ops, changed_range

LEN = 64
ACTIVE = 40


@pytest.fixture
def seq():
    """x[i] = ±timestamp, |x| non-decreasing, trailing zeros = padding."""
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.exponential(2.0, ACTIVE))
    sign = np.where(rng.random(ACTIVE) < 0.6, -1.0, 1.0)
    x = np.zeros(LEN, dtype=np.float32)
    x[:ACTIVE] = (sign * t).astype(np.float32)
    return x


def test_fixture_matches_real_invariant(seq):
    assert is_monotonic(seq)
    assert active_length(seq) == ACTIVE
    assert np.all(seq[ACTIVE:] == 0)


def test_shift_adds_to_timestamps_not_positions(seq):
    out, info = get("shift").apply(seq, np.random.default_rng(0), {"offset": 10})
    assert info["requested"] == 10
    assert info["applied"] == 10
    np.testing.assert_allclose(np.abs(out[:ACTIVE]), np.abs(seq[:ACTIVE]) + 10, rtol=1e-5)
    np.testing.assert_array_equal(np.sign(out[:ACTIVE]), np.sign(seq[:ACTIVE]))
    assert is_monotonic(out)


def test_shift_keeps_padding_untouched(seq):
    out, _ = get("shift").apply(seq, np.random.default_rng(0), {"offset": 10})
    assert np.all(out[ACTIVE:] == 0)


def test_shift_negative_is_limited_by_first_timestamp(seq):
    out, info = get("shift").apply(seq, np.random.default_rng(0), {"offset": -1000})
    assert info["requested"] == -1000
    # the real invariant is on the data: first timestamp stays strictly positive
    assert abs(out[0]) > 0
    assert np.min(np.abs(out[:ACTIVE])) > 0
    assert "note" in info
    s_out, s_in = np.sign(out[:ACTIVE]), np.sign(seq[:ACTIVE])
    assert np.all((s_out == s_in) | (s_out == 0))
    assert is_monotonic(out)


def test_shift_never_lands_a_packet_on_zero(seq):
    """0 is the padding sentinel, so no shifted timestamp may equal 0."""
    first = float(abs(seq[0]))
    for off in (-int(np.ceil(first)), -1000, -3):
        out, _ = get("shift").apply(seq, np.random.default_rng(0), {"offset": off})
        assert np.all(np.abs(out[:ACTIVE]) > 0), f"offset={off} produced a zero timestamp"
        assert is_monotonic(out)


def test_shift_negative_within_first_timestamp_is_exact(seq):
    out, info = get("shift").apply(seq, np.random.default_rng(0), {"offset": -1})
    assert info["applied"] == -1
    assert "note" not in info
    np.testing.assert_allclose(np.abs(out[:ACTIVE]), np.abs(seq[:ACTIVE]) - 1, rtol=1e-5)
    assert np.min(np.abs(out[:ACTIVE])) > 0


def test_shift_on_flow_starting_near_zero_ignores_negative_offset(seq):
    """Flows whose first packet sits at ~0 cannot shift backwards at all."""
    x = seq.copy()
    x[0] = 4e-4
    out, info = get("shift").apply(x, np.random.default_rng(0), {"offset": -50})
    assert info["applied"] == 0
    assert "note" in info
    assert np.all(np.abs(out[:ACTIVE]) > 0)
    np.testing.assert_array_equal(out, x)


def test_jitter_preserves_monotonic_timestamps(seq):
    out, info = get("jitter").apply(seq, np.random.default_rng(1), {"sigma": 1.0})
    assert is_monotonic(out)
    assert info["moved"] > 0
    assert not np.array_equal(out[:ACTIVE], seq[:ACTIVE])


def test_jitter_keeps_direction_sequence_identical(seq):
    """The contract: only timing moves, the direction at each position never changes."""
    out, info = get("jitter").apply(seq, np.random.default_rng(4), {"sigma": 5.0})
    np.testing.assert_array_equal(np.sign(out), np.sign(seq))
    assert info["order_preserved"] is True


def test_jitter_keeps_first_timestamp_and_total_duration(seq):
    out, _ = get("jitter").apply(seq, np.random.default_rng(5), {"sigma": 2.0})
    assert abs(out[0]) == pytest.approx(abs(seq[0]), abs=1e-4)
    assert abs(out[ACTIVE - 1]) == pytest.approx(abs(seq[ACTIVE - 1]), rel=1e-4)


def test_jitter_does_not_drift_the_flow_duration(seq):
    """Per-interval noise without renormalisation would random-walk the span."""
    out, _ = get("jitter").apply(seq, np.random.default_rng(2), {"sigma": 1.0})
    span_before = float(np.abs(seq[:ACTIVE]).max())
    span_after = float(np.abs(out[:ACTIVE]).max())
    assert span_after == pytest.approx(span_before, rel=1e-4)


def test_jitter_zero_sigma_is_identity(seq):
    out, info = get("jitter").apply(seq, np.random.default_rng(1), {"sigma": 0.0})
    np.testing.assert_array_equal(out, seq)
    assert info["moved"] == 0


def test_scale_anchors_at_first_packet_and_scales_intervals(seq):
    out, info = get("scale").apply(seq, np.random.default_rng(0), {"factor": 2.0})
    mag_in = np.abs(seq[:ACTIVE])
    mag_out = np.abs(out[:ACTIVE])
    # every interval is scaled by exactly the factor, so ratios are preserved
    np.testing.assert_allclose(np.diff(mag_out), 2.0 * np.diff(mag_in), rtol=1e-5)
    # the flow start does not move
    assert mag_out[0] == pytest.approx(mag_in[0], abs=1e-6)
    # directions stay at the same positions
    np.testing.assert_array_equal(np.sign(out), np.sign(seq))
    assert info["order_preserved"] is True
    assert is_monotonic(out)


def test_scale_shrinking_keeps_order_and_positive_timestamps(seq):
    out, _ = get("scale").apply(seq, np.random.default_rng(0), {"factor": 0.5})
    np.testing.assert_array_equal(np.sign(out), np.sign(seq))
    assert is_monotonic(out)
    assert np.all(np.abs(out[:ACTIVE]) > 0)


def test_scale_never_moves_the_first_packet(seq):
    """Anchor invariant: no matter the factor, t_0 is untouched."""
    first = float(abs(seq[0]))
    for f in (0.5, 0.75, 1.0, 1.25, 1.5):
        out, _ = get("scale").apply(seq, np.random.default_rng(0), {"factor": f})
        assert abs(out[0]) == pytest.approx(first, abs=1e-6)


def test_truncate_default_window_is_identity(seq):
    out, _ = get("truncate").apply(seq, np.random.default_rng(0), {"start": 0.0, "end": 1.0})
    np.testing.assert_array_equal(out, seq)


def test_truncate_keeps_only_the_selected_window(seq):
    out, info = get("truncate").apply(
        seq, np.random.default_rng(0), {"start": 0.25, "end": 0.75}
    )
    a, b = int(round(ACTIVE * 0.25)), int(round(ACTIVE * 0.75))
    assert info["kept"] == b - a
    assert np.all(out[:a] == 0)
    np.testing.assert_array_equal(out[a:b], seq[a:b])
    assert np.all(out[b:] == 0)
    assert is_monotonic(out)


def test_truncate_keeps_left_side_when_end_equals_start(seq):
    """A zero-width window removes the whole flow."""
    out, info = get("truncate").apply(seq, np.random.default_rng(0), {"start": 0.5, "end": 0.5})
    assert info["kept"] == 0
    assert np.all(out == 0)


def test_truncate_sanitize_swaps_inverted_window():
    p = get("truncate").sanitize({"start": 0.8, "end": 0.2})
    assert p["start"] == 0.2 and p["end"] == 0.8


def test_inject_zero_density_is_identity(seq):
    out, info = get("inject").apply(seq, np.random.default_rng(0), {"density": 0})
    np.testing.assert_array_equal(out, seq)
    assert info["added"] == 0


def test_inject_adds_the_requested_number_of_packets(seq):
    out, info = get("inject").apply(seq, np.random.default_rng(1), {"density": 50})
    assert info["added"] == ACTIVE // 2
    assert info["total_after"] == ACTIVE + ACTIVE // 2
    assert active_length(out) == ACTIVE + ACTIVE // 2
    assert is_monotonic(out)


def test_inject_never_exceeds_double_the_original(seq):
    out, info = get("inject").apply(seq, np.random.default_rng(2), {"density": 100})
    assert info["added"] <= ACTIVE
    assert info["total_after"] <= 2 * ACTIVE
    assert active_length(out) <= 2 * ACTIVE


def test_inject_keeps_original_packets_as_a_subsequence(seq):
    """The real packets must survive untouched when nothing is pushed out of the window."""
    out, info = get("inject").apply(seq, np.random.default_rng(3), {"density": 60})
    assert info["dropped_tail"] == 0
    k = info["added"]
    survivors = np.delete(
        out[: ACTIVE + k].astype(np.float64), _injected_positions(seq, out, ACTIVE, k)
    )
    np.testing.assert_allclose(survivors, seq[:ACTIVE])


def _injected_positions(seq, out, active, k):
    """Positions of the k values that are not part of the original sequence."""
    orig = list(seq[:active].astype(np.float64))
    pos = []
    for i, v in enumerate(out[: active + k].astype(np.float64)):
        if orig and v == orig[0]:
            orig.pop(0)
        else:
            pos.append(i)
    assert len(pos) == k
    return np.array(pos)


def test_inject_keeps_timestamps_positive_and_monotonic(seq):
    out, _ = get("inject").apply(seq, np.random.default_rng(4), {"density": 100})
    assert np.all(np.abs(out) > 0)
    assert is_monotonic(out)


def test_inject_is_capped_by_the_fixed_buffer():
    x = np.zeros(5000, dtype=np.float32)
    t = np.arange(1, 4001, dtype=np.float32)
    x[:4000] = np.where(np.arange(4000) % 2 == 0, t, -t)
    out, info = get("inject").apply(x, np.random.default_rng(5), {"density": 100})
    assert info["added"] == 4000               # density is relative to the original count
    assert info["total_after"] == 5000         # never exceeds the fixed window
    assert info["dropped_tail"] == 3000        # originals pushed out of the window
    assert "note" in info
    assert active_length(out) == 5000


@pytest.mark.parametrize("name", list(REGISTRY))
def test_every_op_is_shape_stable_and_defaults_are_sane(name, seq):
    op = get(name)
    out, _ = op.apply(seq, np.random.default_rng(0), op.defaults())
    assert out.shape == seq.shape
    assert np.isfinite(out).all()
    assert np.all(out[active_length(out) :] == 0)


@pytest.mark.parametrize("name", ["shift", "jitter", "scale", "truncate"])
def test_time_domain_ops_keep_series_valid(name, seq):
    op = get(name)
    out, _ = op.apply(seq, np.random.default_rng(3), op.defaults())
    assert is_monotonic(out), f"{name} produced an invalid timestamp series"


def test_sanitize_clamps_out_of_range_values():
    assert get("shift").sanitize({"offset": 99_999})["offset"] == 500
    assert get("inject").sanitize({"density": -5})["density"] == 0
    assert get("inject").sanitize({"density": 500})["density"] == 100


def test_pipeline_is_deterministic_per_seed(seq):
    specs = [{"name": "jitter", "params": {"sigma": 1.0}}]
    a, _ = apply_ops(seq, specs, seed=7, index=3)
    b, _ = apply_ops(seq, specs, seed=7, index=3)
    c, _ = apply_ops(seq, specs, seed=8, index=3)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_pipeline_skips_disabled_ops(seq):
    specs = [{"name": "shift", "enabled": False, "params": {"offset": 8}}]
    out, details = apply_ops(seq, specs, seed=1, index=0)
    np.testing.assert_array_equal(out, seq)
    assert details == []


def test_pipeline_stays_monotonic_under_composition(seq):
    specs = [
        {"name": "shift", "params": {"offset": 20}},
        {"name": "jitter", "params": {"sigma": 1.5}},
        {"name": "scale", "params": {"factor": 1.3}},
        {"name": "truncate", "params": {"keep": 0.9}},
    ]
    out, _ = apply_ops(seq, specs, seed=11, index=0)
    assert is_monotonic(out)


def test_changed_range_reports_span(seq):
    out = seq.copy()
    out[10:14] = 9.0
    r = changed_range(seq, out)
    assert r == {"count": 4, "first": 10, "last": 13}


def test_op_schemas_are_serialisable():
    for item in schemas():
        assert item["name"] and item["label"]
        for p in item["params"]:
            assert p["type"] in ("int", "float", "select")
            assert "default" in p
