import asyncio
from types import SimpleNamespace

import pytest
import requests

from ring_smart_alerts.config import ConfigError, Settings
from ring_smart_alerts.cooldown import MotionCooldown
from ring_smart_alerts.detector import Detection
from ring_smart_alerts.main import _process_event
from ring_smart_alerts.notifier import HANotifier, NotifyError

BASE_ENV = {"RING_EMAIL": "a", "RING_PASSWORD": "b", "HA_URL": "http://ha.local:8123",
            "HA_TOKEN": "tok", "HA_NOTIFY_TARGET": "mobile_app_pixel"}


def settings(**overrides):
    return Settings(ring_email="a", ring_password="b", ha_url="http://ha.local:8123",
                    ha_token="tok", ha_notify_target="mobile_app_pixel", **overrides)


# --- config -------------------------------------------------------------------

def test_event_type_is_off_by_default_and_validated(monkeypatch):
    for k, v in BASE_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("HA_EVENT_TYPE", raising=False)
    assert Settings.load(env_file=None).ha_event_type == ""
    monkeypatch.setenv("HA_EVENT_TYPE", "ring_smart_alerts")
    assert Settings.load(env_file=None).ha_event_type == "ring_smart_alerts"
    for bad in ("Ring Alerts", "../services/notify", "ring-alerts"):
        monkeypatch.setenv("HA_EVENT_TYPE", bad)
        with pytest.raises(ConfigError):
            Settings.load(env_file=None)


# --- notifier.fire_event ---------------------------------------------------------

class Resp:
    def __init__(self, status=200, text="ok"):
        self.status_code, self.text, self.ok = status, text, status < 400


@pytest.fixture
def posts(monkeypatch):
    calls, replies = [], {}

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        reply = replies.get(url.rsplit("/", 1)[-1], Resp())
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr("ring_smart_alerts.notifier.requests.post", fake_post)
    return calls, replies


def test_fire_event_posts_to_the_events_api(posts):
    calls, _ = posts
    assert HANotifier(settings()).fire_event("ring_smart_alerts", {"camera": "Front Door"}) is True
    call = calls[0]
    assert call["url"] == "http://ha.local:8123/api/events/ring_smart_alerts"
    assert call["json"] == {"camera": "Front Door"}
    assert call["headers"]["Authorization"] == "Bearer tok"


@pytest.mark.parametrize("reply", [Resp(401, "Unauthorized"), requests.ConnectionError("down")])
def test_fire_event_failures_are_logged_not_raised(posts, caplog, reply):
    _, replies = posts
    replies["ring_smart_alerts"] = reply
    assert HANotifier(settings()).fire_event("ring_smart_alerts", {}) is False
    assert "ring_smart_alerts" in caplog.text


# --- through the real event handler -------------------------------------------------

class FakeClient:
    def __init__(self, image=b"jpeg"):
        self.image = image

    async def get_snapshot(self, device):
        return self.image


class FakeDetector:
    def __init__(self, *frames):
        self.frames = list(frames)

    def detect(self, image):
        return self.frames.pop(0)


class RecordingNotifier:
    def __init__(self, fail=False):
        self.sent, self.events, self.fail = [], [], fail

    def notify(self, message, *, title, image):
        if self.fail:
            raise NotifyError("HA down")
        self.sent.append(message)
        return "/api/image/serve/abc/original" if image else None

    def fire_event(self, event_type, data):
        self.events.append((event_type, data))
        return True


COURIER = [Detection("person", 0.91, "courier")]


def run(kind="motion", image=b"jpeg", frames=(COURIER,), notifier=None, cooldown=None, **opts):
    notifier = notifier or RecordingNotifier()
    s = settings(ha_event_type="ring_smart_alerts", **opts)
    device = SimpleNamespace(id=12345, name="Front Door")
    detector = FakeDetector(*frames)

    async def go():
        for _ in range(len(frames)):
            await _process_event(
                device, SimpleNamespace(kind=kind), client=FakeClient(image), detector=detector,
                notifier=notifier, settings=s, cooldown=cooldown,
            )

    asyncio.run(go())
    return notifier


def test_notified_event_carries_everything_an_automation_needs():
    n = run(kind="ding")
    event_type, data = n.events[0]
    assert event_type == "ring_smart_alerts"
    assert data == {
        "camera": "Front Door",
        "device_id": "12345",
        "kind": "ding",
        "labels": ["person"],
        "detections": [{"label": "person", "detail": "courier", "confidence": 0.91}],
        "summary": "a courier",
        "had_snapshot": True,
        "notified": True,
        "image": "/api/image/serve/abc/original",
    }


def test_events_fire_for_skipped_alerts_too():
    cd = MotionCooldown(120)
    car = [Detection("car", 0.8)]
    n = run(frames=(car, car, []), cooldown=cd, notify_on_empty=False)
    assert len(n.sent) == 1
    flags = [(e[1]["notified"], e[1].get("skipped")) for e in n.events]
    assert flags == [(True, None), (False, "cooldown"), (False, "nothing_recognised")]


def test_event_still_fires_when_the_notification_fails():
    n = run(notifier=RecordingNotifier(fail=True))
    data = n.events[0][1]
    assert data["notified"] is False and data["skipped"] == "notify_failed"
    assert "image" not in data


def test_no_snapshot_event():
    data = run(image=None, frames=([],)).events[0][1]
    assert data["had_snapshot"] is False
    assert data["summary"] == "no snapshot available"
    assert data["labels"] == [] and data["notified"] is True


def test_no_event_unless_configured():
    notifier = RecordingNotifier()
    s = settings()  # HA_EVENT_TYPE not set
    asyncio.run(_process_event(
        SimpleNamespace(id=1, name="Front Door"), SimpleNamespace(kind="motion"),
        client=FakeClient(), detector=FakeDetector([Detection("car", 0.8)]),
        notifier=notifier, settings=s,
    ))
    assert notifier.sent and notifier.events == []
