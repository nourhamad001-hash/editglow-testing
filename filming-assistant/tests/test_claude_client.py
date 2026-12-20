import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app import claude_client as cc  # noqa: E402
from app.config import settings  # noqa: E402


def _text_response(json_text: str):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=json_text)])


@pytest.mark.asyncio
async def test_generate_plan_mock_when_no_api_key(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", None)
    monkeypatch.setattr(settings, "claude_mock", False)
    steps, mocked, err = await cc.generate_plan("make tea")
    assert mocked is True
    assert err is None
    assert len(steps) >= 1
    assert all(isinstance(s, cc.PlanStep) for s in steps)


@pytest.mark.asyncio
async def test_generate_plan_forced_mock(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")
    monkeypatch.setattr(settings, "claude_mock", True)
    steps, mocked, err = await cc.generate_plan("make tea")
    assert mocked is True


@pytest.mark.asyncio
async def test_generate_plan_parses_real_response(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")
    monkeypatch.setattr(settings, "claude_mock", False)

    good_json = '''{"steps": [
        {"title": "Intro", "instructions": "say hi", "framing": "close up",
         "completion_criteria": "said hi", "requires_face": true},
        {"title": "Demo", "instructions": "do the thing", "framing": "wide",
         "completion_criteria": "thing done", "requires_face": false}
    ]}'''

    class FakeMessages:
        def create(self, **kwargs):
            return _text_response(good_json)

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr(cc, "_get_client", lambda: FakeClient())
    steps, mocked, err = await cc.generate_plan("make tea")
    assert mocked is False
    assert err is None
    assert len(steps) == 2
    assert steps[0].title == "Intro"
    assert steps[1].requires_face is False


@pytest.mark.asyncio
async def test_generate_plan_falls_back_on_bad_json(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")
    monkeypatch.setattr(settings, "claude_mock", False)

    class FakeMessages:
        def create(self, **kwargs):
            return _text_response("not json at all")

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr(cc, "_get_client", lambda: FakeClient())
    steps, mocked, err = await cc.generate_plan("make tea")
    assert mocked is True
    assert err is not None
    assert len(steps) >= 1  # mock fallback plan


@pytest.mark.asyncio
async def test_generate_plan_falls_back_on_api_exception(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")
    monkeypatch.setattr(settings, "claude_mock", False)

    class FakeMessages:
        def create(self, **kwargs):
            raise ConnectionError("network unreachable")

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr(cc, "_get_client", lambda: FakeClient())
    steps, mocked, err = await cc.generate_plan("make tea")
    assert mocked is True
    assert "network unreachable" in err


def test_extract_json_handles_markdown_fence():
    text = '```json\n{"a": 1}\n```'
    assert cc._extract_json(text) == {"a": 1}


def test_extract_json_handles_plain():
    assert cc._extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_raises_on_no_json():
    with pytest.raises(ValueError):
        cc._extract_json("no json here")


@pytest.mark.asyncio
async def test_request_review_mock_when_no_api_key(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", None)
    monkeypatch.setattr(settings, "claude_mock", False)
    step = cc.PlanStep("Intro", "say hi", "close up", "said hi", True)
    result = await cc.request_review(
        topic="t", step=step, frames=[], transcript_excerpt="", quality_summary="",
        previous_feedback=None,
    )
    assert result.mocked is True
    assert result.status == "uncertain"


@pytest.mark.asyncio
async def test_request_review_parses_real_response(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")
    monkeypatch.setattr(settings, "claude_mock", False)

    good_json = '''{"observation": "you are visible and speaking",
      "status": "incomplete", "instruction": "keep talking",
      "needs_confirmation": false}'''

    class FakeMessages:
        def create(self, **kwargs):
            return _text_response(good_json)

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr(cc, "_get_client", lambda: FakeClient())
    step = cc.PlanStep("Intro", "say hi", "close up", "said hi", True)
    result = await cc.request_review(
        topic="t", step=step, frames=[], transcript_excerpt="hi there",
        quality_summary="brightness=120", previous_feedback=None,
    )
    assert result.status == "incomplete"
    assert result.instruction == "keep talking"
    assert result.mocked is False


@pytest.mark.asyncio
async def test_request_review_invalid_status_becomes_uncertain(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")
    monkeypatch.setattr(settings, "claude_mock", False)

    bad_status_json = '{"observation": "x", "status": "banana", "instruction": "y", "needs_confirmation": false}'

    class FakeMessages:
        def create(self, **kwargs):
            return _text_response(bad_status_json)

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr(cc, "_get_client", lambda: FakeClient())
    step = cc.PlanStep("Intro", "say hi", "close up", "said hi", True)
    result = await cc.request_review(
        topic="t", step=step, frames=[], transcript_excerpt="", quality_summary="",
        previous_feedback=None,
    )
    assert result.status == "uncertain"


@pytest.mark.asyncio
async def test_request_review_tags_each_frame_with_a_timestamp(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")
    monkeypatch.setattr(settings, "claude_mock", False)

    captured = {}

    class FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _text_response(
                '{"observation": "x", "status": "incomplete", "instruction": "y", "needs_confirmation": false}'
            )

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr(cc, "_get_client", lambda: FakeClient())
    step = cc.PlanStep("Intro", "say hi", "close up", "said hi", True)
    frames = [(10.0, b"\xff\xd8\xff\xe0fake-jpeg-1"), (12.5, b"\xff\xd8\xff\xe0fake-jpeg-2")]
    await cc.request_review(
        topic="t", step=step, frames=frames, transcript_excerpt="", quality_summary="",
        previous_feedback=None,
    )
    content = captured["messages"][0]["content"]
    text_blocks = [b["text"] for b in content if b["type"] == "text"]
    image_blocks = [b for b in content if b["type"] == "image"]
    assert len(image_blocks) == 2
    # One timestamp-bearing text block precedes each image, and the two
    # frames' relative timestamps (0.0s and 2.5s apart) are both present.
    assert any("t=0.0s" in t for t in text_blocks)
    assert any("t=2.5s" in t for t in text_blocks)


@pytest.mark.asyncio
async def test_request_review_and_generate_plan_pass_configured_timeout(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")
    monkeypatch.setattr(settings, "claude_mock", False)
    monkeypatch.setattr(settings, "claude_timeout_s", 7.5)

    captured = {}

    class FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            if "Topic:" in str(kwargs.get("messages")) and "system" in kwargs and kwargs["system"] == cc.PLAN_SYSTEM_PROMPT:
                return _text_response('{"steps": [{"title": "A", "instructions": "b", "framing": "c", "completion_criteria": "d", "requires_face": true}]}')
            return _text_response('{"observation": "x", "status": "incomplete", "instruction": "y", "needs_confirmation": false}')

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr(cc, "_get_client", lambda: FakeClient())
    await cc.generate_plan("tea")
    assert captured["timeout"] == 7.5

    step = cc.PlanStep("Intro", "say hi", "close up", "said hi", True)
    await cc.request_review(
        topic="t", step=step, frames=[], transcript_excerpt="", quality_summary="",
        previous_feedback=None,
    )
    assert captured["timeout"] == 7.5


@pytest.mark.asyncio
async def test_request_review_handles_api_failure_without_raising(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "fake-key")
    monkeypatch.setattr(settings, "claude_mock", False)

    class FakeMessages:
        def create(self, **kwargs):
            raise TimeoutError("slow network")

    class FakeClient:
        messages = FakeMessages()

    monkeypatch.setattr(cc, "_get_client", lambda: FakeClient())
    step = cc.PlanStep("Intro", "say hi", "close up", "said hi", True)
    result = await cc.request_review(
        topic="t", step=step, frames=[], transcript_excerpt="", quality_summary="",
        previous_feedback=None,
    )
    assert result.status == "uncertain"
    assert result.error is not None
    assert result.mocked is False
