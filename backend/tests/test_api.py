"""API, validation, security and job-lifecycle tests (pipeline replaced by test stubs)."""
import io
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app import store
from app.main import app


def make_audio(tmp: Path, seconds=3.0, fmt="mp3", silent=False) -> bytes:
    sr = 44100
    t = np.arange(int(sr * seconds)) / sr
    y = np.zeros_like(t) if silent else 0.3 * np.sin(2 * np.pi * 440 * t)
    wav = tmp / "x.wav"
    sf.write(wav, y, sr)
    if fmt == "wav":
        return wav.read_bytes()
    out = tmp / f"x.{fmt}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), str(out)], check=True)
    return out.read_bytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def upload(client, data: bytes, name="song.mp3"):
    return client.post("/api/uploads", files={"file": (name, io.BytesIO(data), "audio/mpeg")})


def wait_for(fn, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.1)
    raise AssertionError("timed out")


def test_upload_flow_and_reuse(client, tmp_path):
    r = upload(client, make_audio(tmp_path))
    assert r.status_code == 201, r.text
    body = r.json()
    uid, tok = body["upload"]["id"], body["token"]
    h = {"X-MusiFind-Token": tok}
    assert body["upload"]["metadata"]["codec"] == "mp3"
    assert abs(body["upload"]["metadata"]["duration_s"] - 3.0) < 0.2
    # Only the decoded copy is kept.
    files = {p.name for p in store.upload_dir(uid).iterdir()}
    assert "audio.wav" in files and not any(f.startswith("original") for f in files)

    up = wait_for(lambda: (u := client.get(f"/api/uploads/{uid}", headers=h).json()["upload"])["status"] == "ready" and u)
    assert up["presence"]["drums"]["probability"] == 0.9

    r = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "guitar"}, headers=h)
    assert r.status_code == 202
    jid = r.json()["job"]["id"]
    job = wait_for(lambda: (j := client.get(f"/api/uploads/{uid}/jobs/{jid}", headers=h).json()["job"])["state"] in ("completed", "failed") and j)
    assert job["state"] == "completed", job
    res = client.get(f"/api/uploads/{uid}/jobs/{jid}/result", headers=h).json()["result"]
    assert res["instrument"] == "guitar" and res["musicxml_tab"] and res["is_simulated"] is True  # stub marks itself simulated
    assert res["isolation"]["model"] == "stub"

    # Same instrument again: served from cache without reprocessing.
    import musifind_transcription as mt
    n = len(mt.calls)
    r = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "guitar"}, headers=h)
    assert r.json()["job"]["state"] == "completed" and r.json()["job"]["cached"] is True
    assert len(mt.calls) == n

    # Another instrument without re-uploading.
    r = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "drums"}, headers=h)
    jid2 = r.json()["job"]["id"]
    wait_for(lambda: client.get(f"/api/uploads/{uid}/jobs/{jid2}", headers=h).json()["job"]["state"] == "completed")
    res2 = client.get(f"/api/uploads/{uid}/jobs/{jid2}/result", headers=h).json()["result"]
    assert res2["instrument"] == "drums" and res2["musicxml_tab"] is None

    # SSE stream ends with the terminal state.
    with client.stream("GET", f"/api/uploads/{uid}/jobs/{jid2}/events", headers=h) as s:
        lines = [json.loads(l[6:]) for l in s.iter_lines() if l.startswith("data: ")]
    assert lines[-1]["job"]["state"] == "completed"

    assert client.delete(f"/api/uploads/{uid}", headers=h).status_code == 204
    assert client.get(f"/api/uploads/{uid}", headers=h).status_code == 404


def test_access_control(client, tmp_path):
    body = upload(client, make_audio(tmp_path)).json()
    uid = body["upload"]["id"]
    assert client.get(f"/api/uploads/{uid}").status_code == 404
    assert client.get(f"/api/uploads/{uid}", headers={"X-MusiFind-Token": "wrong"}).status_code == 404
    assert client.get("/api/uploads/../../etc", headers={"X-MusiFind-Token": "x"}).status_code == 404
    assert client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "guitar"}).status_code == 404


def test_rejects_bad_files(client, tmp_path):
    assert upload(client, b"hello world" * 100, "song.mp3").json()["detail"]["code"] == "unsupported_type"
    assert upload(client, make_audio(tmp_path), "song.exe").status_code == 415
    # Valid WAV renamed to .mp3: content and extension disagree.
    assert upload(client, make_audio(tmp_path, fmt="wav"), "song.mp3").status_code == 415
    # Truncated / corrupted MP3.
    data = make_audio(tmp_path)
    r = upload(client, data[:200], "song.mp3")
    assert r.status_code == 422, r.text
    # Silent recording.
    r = upload(client, make_audio(tmp_path, silent=True), "song.mp3")
    assert r.status_code == 422 and "silent" in r.json()["detail"]["message"]
    # Too short.
    r = upload(client, make_audio(tmp_path, seconds=0.5), "song.mp3")
    assert r.status_code == 422 and r.json()["detail"]["code"] == "too_short"
    # No leftovers from rejected uploads.
    for uid in store.list_upload_ids():
        assert store.get_upload(uid) is not None


def test_invalid_instrument(client, tmp_path):
    body = upload(client, make_audio(tmp_path)).json()
    h = {"X-MusiFind-Token": body["token"]}
    r = client.post(f"/api/uploads/{body['upload']['id']}/jobs", json={"instrument": "kazoo"}, headers=h)
    assert r.status_code == 422


def test_separation_failure_is_reported(client, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_FAIL_SEPARATION", "1")
    body = upload(client, make_audio(tmp_path)).json()
    uid, h = body["upload"]["id"], {"X-MusiFind-Token": body["token"]}
    jid = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "piano"}, headers=h).json()["job"]["id"]
    job = wait_for(lambda: (j := client.get(f"/api/uploads/{uid}/jobs/{jid}", headers=h).json()["job"])["state"] in ("completed", "failed") and j)
    assert job["state"] == "failed"
    assert job["error"]["message"] == "The piano could not be isolated reliably."
    assert client.get(f"/api/uploads/{uid}/jobs/{jid}/result", headers=h).status_code == 409


def test_retention_sweep(client, tmp_path):
    body = upload(client, make_audio(tmp_path)).json()
    uid = body["upload"]["id"]
    wait_for(lambda: uid not in __import__("app.jobs", fromlist=["manager"]).manager.active_uploads())
    store.update_upload(uid, last_access=0)
    removed = store.sweep_expired(set())
    assert uid in removed and not store.upload_dir(uid).exists()


def test_prefetch_and_early_preview(client, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_PREVIEW", "1")
    r = upload(client, make_audio(tmp_path, seconds=4.0))
    uid, tok = r.json()["upload"]["id"], r.json()["token"]
    h = {"X-MusiFind-Token": tok}
    wait_for(lambda: client.get(f"/api/uploads/{uid}", headers=h).json()["upload"]["status"] == "ready")
    # Separation starts in the background once the upload is analyzed.
    wait_for(lambda: (store.upload_dir(uid) / "separation" / "prefetched").exists())
    j = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "guitar"}, headers=h).json()["job"]
    assert client.get(f"/api/uploads/{uid}/jobs/{j['id']}/preview", headers=h).status_code in (200, 404)
    done = wait_for(lambda: (lambda jj: jj if jj["state"] in ("completed", "failed") else None)(
        client.get(f"/api/uploads/{uid}/jobs/{j['id']}", headers=h).json()["job"]))
    assert done["state"] == "completed", done
    assert done["preview_until_s"] == 1.5
    p = client.get(f"/api/uploads/{uid}/jobs/{j['id']}/preview", headers=h)
    assert p.status_code == 200
    assert p.json()["result"]["preview"]["until_s"] == 1.5
    assert p.json()["result"]["musicxml"].lstrip().startswith("<?xml")
    # The final result is separate and complete.
    assert "preview" not in client.get(f"/api/uploads/{uid}/jobs/{j['id']}/result", headers=h).json()["result"]
    # Preview needs the token like everything else.
    assert client.get(f"/api/uploads/{uid}/jobs/{j['id']}/preview").status_code == 404


def test_high_quality_accepted(client, tmp_path):
    r = upload(client, make_audio(tmp_path))
    uid, tok = r.json()["upload"]["id"], r.json()["token"]
    h = {"X-MusiFind-Token": tok}
    j = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "drums", "quality": "high"}, headers=h)
    assert j.status_code == 202, j.text
    assert client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "drums", "quality": "ultra"}, headers=h).status_code == 422


def test_guitar_quick_draft(client, tmp_path, monkeypatch):
    """Guitar: a quick draft (first part, then the whole song) is shown before the accurate score."""
    monkeypatch.setenv("STUB_DRAFT", "1")
    monkeypatch.setenv("STUB_PREVIEW", "1")  # the accurate run's own partial previews must be skipped
    r = upload(client, make_audio(tmp_path, seconds=4.0))
    uid, h = r.json()["upload"]["id"], {"X-MusiFind-Token": r.json()["token"]}
    wait_for(lambda: client.get(f"/api/uploads/{uid}", headers=h).json()["upload"]["status"] == "ready")
    j = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "guitar"}, headers=h).json()["job"]
    done = wait_for(lambda: (lambda jj: jj if jj["state"] in ("completed", "failed") else None)(
        client.get(f"/api/uploads/{uid}/jobs/{j['id']}", headers=h).json()["job"]))
    assert done["state"] == "completed", done
    assert done["preview_until_s"] == 4.0 and done["preview_draft"] is True
    p = client.get(f"/api/uploads/{uid}/jobs/{j['id']}/preview", headers=h).json()["result"]
    assert p["preview"] == {"until_s": 4.0, "draft": True, "full": True}
    assert p["isolation"]["model"] == "stub draft"
    final = client.get(f"/api/uploads/{uid}/jobs/{j['id']}/result", headers=h).json()["result"]
    assert final["isolation"]["model"] == "stub" and "preview" not in final


def test_piano_gets_no_draft(client, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_DRAFT", "1")
    r = upload(client, make_audio(tmp_path, seconds=4.0))
    uid, h = r.json()["upload"]["id"], {"X-MusiFind-Token": r.json()["token"]}
    j = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "piano"}, headers=h).json()["job"]
    done = wait_for(lambda: (lambda jj: jj if jj["state"] in ("completed", "failed") else None)(
        client.get(f"/api/uploads/{uid}/jobs/{j['id']}", headers=h).json()["job"]))
    assert done["state"] == "completed" and not done.get("preview_draft")
