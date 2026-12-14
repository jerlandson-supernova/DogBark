"""Pub/Sub delivers at least once; each SDM event should be logged once."""

import base64
import json
import uuid

import pytest

import nest_dog_bark_logger as app_module
from fakes import FakeClassifier, FakeSDMClient, FakeSheetLogger

SOUND = "sdm.devices.events.CameraSound.Sound"
MOTION = "sdm.devices.events.CameraMotion.Motion"
DEVICE = "enterprises/project-id/devices/device-id"


def envelope(event_key, event_id, timestamp="2026-04-08T00:05:14.354Z"):
    payload = {
        "eventId": str(uuid.uuid4()),
        "timestamp": timestamp,
        "resourceUpdate": {
            "name": DEVICE,
            "events": {event_key: {"eventSessionId": "session-1", "eventId": event_id}},
        },
        "userId": "user-id",
    }
    data = base64.b64encode(json.dumps(payload).encode()).decode()
    return {"message": {"data": data, "messageId": "1"}, "subscription": "sub"}


@pytest.fixture
def services(monkeypatch):
    classifier, sheet = FakeClassifier(), FakeSheetLogger()
    monkeypatch.setattr(app_module, "sdm_client", FakeSDMClient())
    monkeypatch.setattr(app_module, "audio_classifier", classifier)
    monkeypatch.setattr(app_module, "sheet_logger", sheet)
    return classifier, sheet


def new_event_id():
    # Unique per test, so no test depends on what earlier tests delivered.
    return f"event-{uuid.uuid4()}"


def test_redelivered_sound_event_is_logged_and_captured_once(services):
    classifier, sheet = services
    msg = envelope(SOUND, new_event_id())

    app_module.process_sdm_event(msg)
    app_module.process_sdm_event(msg)

    assert len(sheet.rows) == 1
    assert classifier.captures == 1


def test_redelivery_while_first_delivery_is_still_capturing_is_skipped(services):
    # Pub/Sub redelivers when the 8-second capture runs past the ack deadline.
    classifier, sheet = services
    msg = envelope(SOUND, new_event_id())
    classifier.during_capture = lambda: app_module.process_sdm_event(msg)

    app_module.process_sdm_event(msg)

    assert len(sheet.rows) == 1
    assert classifier.captures == 1


def test_redelivered_motion_event_is_logged_once(services):
    _, sheet = services
    msg = envelope(MOTION, new_event_id())

    app_module.process_sdm_event(msg)
    app_module.process_sdm_event(msg)

    assert [row[2] for row in sheet.rows] == ["Motion Detected"]


def test_event_whose_delivery_failed_is_logged_on_retry(services):
    _, sheet = services
    msg = envelope(SOUND, new_event_id())
    sheet.fail_next_append = True

    with pytest.raises(ConnectionError):
        app_module.process_sdm_event(msg)
    app_module.process_sdm_event(msg)

    assert len(sheet.rows) == 1


def test_distinct_events_are_all_logged(services):
    _, sheet = services
    first, second = new_event_id(), new_event_id()

    app_module.process_sdm_event(envelope(SOUND, first))
    app_module.process_sdm_event(envelope(SOUND, second))

    assert [row[3] for row in sheet.rows] == [first, second]
