from framesentinel.detection.events import EventBuilder, EventState
from framesentinel.models import DetectionSettings


def settings(**changes):
    values = dict(
        activity_ratio_threshold=0.02, minimum_activity_duration_ms=300,
        event_gap_ms=1000, pre_event_padding_ms=100, post_event_padding_ms=200,
    )
    values.update(changes)
    return DetectionSettings(**values)


def feed(builder, samples):
    output = []
    for timestamp, score in samples:
        output.extend(builder.update(timestamp, score, f"frame-{timestamp}"))
    output.extend(builder.flush())
    return output


def test_short_false_trigger_is_rejected():
    builder = EventBuilder("roi", settings(), duration_ms=5000)
    assert feed(builder, [(0, 0), (100, .1), (250, .1), (300, 0)]) == []
    assert builder.state is EventState.IDLE


def test_close_bursts_merge_and_peak_payload_is_retained():
    builder = EventBuilder("roi", settings(), duration_ms=5000)
    events = feed(builder, [
        (100, .03), (300, .04), (500, .05), (700, 0),
        (1100, .10), (1300, .04), (1500, 0), (2600, 0),
    ])
    assert len(events) == 1
    event = events[0]
    assert event.event.start_ms == 0
    assert event.event.end_ms == 1500
    assert event.event.peak_change_ratio == .10
    assert event.peak_payload == "frame-1100"


def test_distant_bursts_form_separate_events_and_end_flushes():
    builder = EventBuilder("roi", settings(event_gap_ms=500), duration_ms=3000)
    events = feed(builder, [
        (0, .03), (200, .04), (400, .05), (600, 0), (1000, 0),
        (1200, .03), (1400, .04), (1600, .05),
    ])
    assert len(events) == 2
    assert events[0].event.start_ms == 0  # pre-padding clamped at video start
    assert events[1].event.end_ms == 1800  # post-padding applied at EOF

