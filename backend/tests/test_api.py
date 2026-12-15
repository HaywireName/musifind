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


def make_audio(tmp: Path, seconds=3.0, fmt="mp3", silent=False, freq=440.0) -> bytes:
    sr = 44100
    t = np.arange(int(sr * seconds)) / sr
    y = np.zeros_like(t) if silent else 0.3 * np.sin(2 * np.pi * freq * t)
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
    # The classic flow, used when the transcription package has no `stream` module.
    from app import pipeline
    monkeypatch.setattr(pipeline, "stream_available", lambda: False)
    monkeypatch.setenv("STUB_PREVIEW", "1")
    r = upload(client, make_audio(tmp_path, seconds=4.0))
    uid, tok = r.json()["upload"]["id"], r.json()["token"]
    h = {"X-MusiFind-Token": tok}
    wait_for(lambda: client.get(f"/api/uploads/{uid}", headers=h).json()["upload"]["status"] == "ready")
    # Separation starts in the background once the upload is analyzed.
    sha = store.get_upload(uid)["sha256"]
    wait_for(lambda: (store.settings.cache_root / sha / "separation" / "prefetched").exists())
    j = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "guitar"}, headers=h).json()["job"]
    assert client.get(f"/api/uploads/{uid}/jobs/{j['id']}/preview", headers=h).status_code in (200, 404)
    done = wait_for(lambda: (lambda jj: jj if jj["state"] in ("completed", "failed") else None)(
        client.get(f"/api/uploads/{uid}/jobs/{j['id']}", headers=h).json()["job"]))
    assert done["state"] == "completed", done
    assert done["preview_until_s"] == 1.5, done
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


# ---- streaming score + hash cache ----------------------------------------------------------

def ready_upload(client, data: bytes):
    body = upload(client, data).json()
    uid, h = body["upload"]["id"], {"X-MusiFind-Token": body["token"]}
    wait_for(lambda: client.get(f"/api/uploads/{uid}", headers=h).json()["upload"]["status"] == "ready")
    return uid, h


def wait_job(client, uid, jid, h, timeout=20):
    return wait_for(lambda: (j := client.get(f"/api/uploads/{uid}/jobs/{jid}", headers=h).json()["job"])["state"]
                    in ("completed", "failed") and j, timeout)


def sse_messages(client, uid, jid, h):
    with client.stream("GET", f"/api/uploads/{uid}/jobs/{jid}/events", headers=h) as s:
        return [json.loads(l[6:]) for l in s.iter_lines() if l.startswith("data: ")]


def test_streaming_partials(client, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_SEP_DELAY", "0.8")
    uid, h = ready_upload(client, make_audio(tmp_path, seconds=8.0, freq=330))
    jid = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "guitar"}, headers=h).json()["job"]["id"]
    msgs = sse_messages(client, uid, jid, h)

    partials = [m["partial"] for m in msgs if m["type"] == "partial"]
    jobs = [m["job"] for m in msgs if m["type"] == "job"]
    assert jobs[-1]["state"] == "completed", jobs[-1]
    assert msgs[-1]["type"] == "job"  # every partial arrives before the terminal event
    assert len(partials) >= 3
    first = partials[0]
    # The first partial is the empty score: every bar known, nothing transcribed yet.
    assert first["revision"] == 0 and first["measures"] == {"total": 4, "ready": []}
    assert first["bar_times"] == [0.0, 2.0, 4.0, 6.0, 8.0] and first["duration_s"] == 8.0
    assert first["covered_s"] == [] and first["musicxml"].lstrip().startswith("<?xml")
    assert first["musicxml_tab"]
    revs = [p["revision"] for p in partials]
    assert revs == sorted(revs) and len(set(revs)) == len(revs)
    # Measures fill in over time; the last partial is the final score.
    assert partials[-1]["final"] is True and partials[-1]["measures"]["ready"] == [1, 2, 3, 4]
    assert partials[-1]["covered_s"] == [[0.0, 8.0]]
    assert any(0 < len(p["measures"]["ready"]) < 4 for p in partials)
    assert jobs[-1]["streaming"] is True and jobs[-1]["measures"] == {"total": 4, "ready": 4}

    # Final result: same shape as the classic flow.
    res = client.get(f"/api/uploads/{uid}/jobs/{jid}/result", headers=h).json()["result"]
    assert set(res) >= {"instrument", "mode", "quality", "is_simulated", "isolation", "transcription",
                        "musicxml", "musicxml_tab", "stem_preview", "timings", "created_at"}
    assert res["instrument"] == "guitar" and res["isolation"]["model"] == "stub" and res["is_simulated"] is True
    assert res["musicxml"].count("<pitch>") == 4  # one stub note per transcribed bar, none invented
    assert "preview" not in res
    # Merged per-segment metadata reaches assemble.
    assert res["transcription"]["engine"] == {"model": "stub engine"}
    assert res["transcription"]["removed"] == {"stub_removed": 4}

    # Latest partial over HTTP, and on SSE reconnect of a running job (here: completed -> just the job).
    p = client.get(f"/api/uploads/{uid}/jobs/{jid}/partial", headers=h)
    assert p.status_code == 200 and p.json()["partial"]["final"] is True


def test_partial_slices_cover_segments(client, tmp_path):
    """Segments are cut from out-of-order, non-bar-aligned separated ranges with context."""
    import musifind_transcription.stream as ms
    n = len(ms.calls)
    uid, h = ready_upload(client, make_audio(tmp_path, seconds=6.0, freq=550))
    jid = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "piano"}, headers=h).json()["job"]["id"]
    assert wait_job(client, uid, jid, h)["state"] == "completed"
    det = [c for c in ms.calls[n:] if c[0] == "detect"]
    assert sorted(c[1] for c in det) == [0.0, 2.0, 4.0]
    for _, keep_from, keep_to, offset, slice_s in det:
        assert offset <= keep_from and offset + slice_s >= keep_to - 0.01  # stub also asserts this
        assert offset >= keep_from - 1.0 - 1e-6 and slice_s <= keep_to - keep_from + 2.0 + 0.01


def test_focus_changes_order(client, tmp_path, monkeypatch):
    import musifind_transcription.stream as ms
    from app.jobs import manager
    monkeypatch.setattr(manager, "workers", 1)
    monkeypatch.setenv("STUB_WAIT_FOCUS", "1")   # separation waits until the page reports a focus
    monkeypatch.setenv("STUB_NO_SEGMENTS", "1")  # ... and then delivers the whole stem at once
    uid, h = ready_upload(client, make_audio(tmp_path, seconds=8.0, freq=660))
    jid = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "piano"}, headers=h).json()["job"]["id"]
    wait_for(lambda: client.get(f"/api/uploads/{uid}/jobs/{jid}/partial", headers=h).status_code == 200)
    n = len(ms.calls)
    for bad in ({"measure": 0}, {"measure": "3"}, {"measure": 2.5}, {}, {"measure": 10**9}):
        assert client.post(f"/api/uploads/{uid}/jobs/{jid}/focus", json=bad, headers=h).status_code == 422
    r = client.post(f"/api/uploads/{uid}/jobs/{jid}/focus", json={"measure": 3}, headers=h)
    assert r.status_code == 202, r.text
    assert wait_job(client, uid, jid, h)["state"] == "completed"
    order = [c[1] for c in ms.calls[n:] if c[0] == "detect"]
    # Measure 3 first, then the bars after it, then the ones before.
    assert order == [4.0, 6.0, 2.0, 0.0], order


def test_segment_retry_and_failure(client, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_SEGMENT_FLAKY", "2.0")  # fails once: retried, job completes
    uid, h = ready_upload(client, make_audio(tmp_path, seconds=6.0, freq=700))
    jid = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "drums"}, headers=h).json()["job"]["id"]
    assert wait_job(client, uid, jid, h)["state"] == "completed"

    monkeypatch.delenv("STUB_SEGMENT_FLAKY")
    monkeypatch.setenv("STUB_SEGMENT_FAIL", "2.0")  # fails every time: job fails, no fake score
    jid = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "piano"}, headers=h).json()["job"]["id"]
    job = wait_job(client, uid, jid, h)
    assert job["state"] == "failed" and job["error"]["code"] == "transcription_failed"
    assert job["error"]["message"] == "The piano part could not be transcribed reliably."
    assert client.get(f"/api/uploads/{uid}/jobs/{jid}/result", headers=h).status_code == 409


def test_hash_cache_second_upload_is_instant(client, tmp_path):
    import musifind_separation as msep
    import musifind_transcription.stream as ms
    data = make_audio(tmp_path, seconds=4.0, freq=880)
    uid, h = ready_upload(client, data)
    jid = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "guitar"}, headers=h).json()["job"]["id"]
    assert wait_job(client, uid, jid, h)["state"] == "completed"
    first = client.get(f"/api/uploads/{uid}/jobs/{jid}/result", headers=h).json()["result"]
    sha = store.get_upload(uid)["sha256"]
    cdir = store.settings.cache_root / sha
    assert (cdir / "grid.json").exists() and (cdir / "presence.json").exists()
    assert (cdir / "results" / "guitar-standard-standard.json").exists()
    assert msep.calls[-1][1] == str(cdir / "separation")  # separation cached by hash, not per upload
    assert client.delete(f"/api/uploads/{uid}", headers=h).status_code == 204

    n_sep, n_tx = len(msep.calls), len(ms.calls)
    uid2, h2 = ready_upload(client, data)
    assert uid2 != uid and store.get_upload(uid2)["sha256"] == sha
    r = client.post(f"/api/uploads/{uid2}/jobs", json={"instrument": "guitar"}, headers=h2).json()["job"]
    assert r["state"] == "completed" and r["cached"] is True
    res = client.get(f"/api/uploads/{uid2}/jobs/{r['id']}/result", headers=h2).json()["result"]
    assert res["musicxml"] == first["musicxml"]
    assert len(msep.calls) == n_sep and len(ms.calls) == n_tx  # nothing recomputed
    # The other upload's token cannot reach this one, cache or not.
    assert client.get(f"/api/uploads/{uid2}/jobs/{r['id']}/result", headers=h).status_code == 404

    # Unused cache entries expire; ones still referenced by an upload are kept.
    assert sha not in store.sweep_cache(store.live_upload_hashes(), now=time.time() + 10**7)
    assert cdir.exists()
    store.delete_upload(uid2)
    assert sha in store.sweep_cache(store.live_upload_hashes(), now=time.time() + 10**7)
    assert not cdir.exists()


def test_new_endpoints_need_token(client, tmp_path):
    uid, h = ready_upload(client, make_audio(tmp_path, seconds=3.0, freq=990))
    jid = client.post(f"/api/uploads/{uid}/jobs", json={"instrument": "drums"}, headers=h).json()["job"]["id"]
    wait_job(client, uid, jid, h)
    other_uid, other_h = ready_upload(client, make_audio(tmp_path, seconds=3.0, freq=1100))
    for hdr in ({}, {"X-MusiFind-Token": "wrong"}, other_h):
        assert client.get(f"/api/uploads/{uid}/jobs/{jid}/partial", headers=hdr).status_code == 404
        assert client.post(f"/api/uploads/{uid}/jobs/{jid}/focus", json={"measure": 1}, headers=hdr).status_code == 404
    # A job id under another upload is not found even with that upload's valid token.
    assert client.get(f"/api/uploads/{other_uid}/jobs/{jid}/partial", headers=other_h).status_code == 404
    assert client.get(f"/api/uploads/{uid}/jobs/{jid}/partial", headers=h).status_code == 200
