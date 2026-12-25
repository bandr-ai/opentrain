"""A file a job's row names opens from its graph: one on this machine, or one still only on the Modal volume."""

import base64
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from opentrain.kernel import job_files, rows, views
from opentrain.kernel import managed_job as mj
from opentrain.kernel.project import Project

VIEW = [{"kind": "points", "x": "secs", "y": "mb", "open": "file"}]


@pytest.fixture
def project(tmp_path):
    return Project(tmp_path / "work", state=tmp_path / "state")


def _job(project, *files, **rec):
    job = project.store.create("job", {"kind": "command", "state": "running", "time": {"started": time.time()},
                                       "views": VIEW, "workdir": str(project.directory), **rec})
    for i, f in enumerate(files, 1):
        rows.append(Path(project.state) / "jobs", job["id"], {"secs": i, "mb": i, "file": str(f)})
    return job


def _local(project, name, data=b"RIFF"):
    out = Path(project.state) / "outputs" / "k1"
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    (out / name).write_bytes(data)
    return out


def test_a_local_file_opens_by_any_name_the_script_gave_it(project):
    out = _local(project, "clips/a.wav")
    Path(project.directory).mkdir()
    (Path(project.directory) / "b.png").write_bytes(b"\x89PNG")
    job = _job(project, "clips/a.wav", "$OT_OUT/clips/a.wav", out / "clips/a.wav", "b.png", outputs=str(out))
    for said in ("clips/a.wav", "$OT_OUT/clips/a.wav", str(out / "clips/a.wav")):
        assert job_files.find(project, job, said) == (out / "clips/a.wav").resolve()
    assert job_files.find(project, job, "b.png").name == "b.png"


def test_only_a_file_a_row_names_inside_the_jobs_folders_opens(project, tmp_path):
    out = _local(project, "a.wav")
    (tmp_path / "secret.txt").write_text("x")
    (out / "link.txt").symlink_to(tmp_path / "secret.txt")
    said = [tmp_path / "secret.txt", "../../../secret.txt", "$OT_OUT/../../../secret.txt", "link.txt", "gone.wav"]
    job = _job(project, *said, outputs=str(out))
    for s in [*said, "a.wav"]:  # a.wav is there, but no row names it
        with pytest.raises(job_files.NoFile):
            job_files.find(project, job, str(s))


def test_keys_held_out_tasks_and_text_outside_the_output_folder_never_open(project, monkeypatch):
    work = Path(project.directory)
    (work / ".opentrain" / "heldout").mkdir(parents=True)
    for f in ("cookie.key", ".env", "notes.txt", "a.wav", ".opentrain/heldout/t.wav", "key.png"):
        (work / f).write_text("x")
    from opentrain.kernel import sandbox

    monkeypatch.setattr(sandbox, "secrets", lambda: [str((work / "key.png").resolve())])
    said = ["cookie.key", ".env", "notes.txt", ".opentrain/heldout/t.wav", "key.png", "z" * 400, "nul\0", "a.wav"]
    job = _job(project, *said, outputs=str(_local(project, "b.wav")))
    for s in said[:-1]:
        with pytest.raises(job_files.NoFile):
            job_files.find(project, job, s)
        assert job_files.trouble(project, job, s)
    assert job_files.find(project, job, "a.wav")


@pytest.fixture
def volume(monkeypatch):
    held, reads = {}, []  # held: {path: (bytes, date)}
    monkeypatch.setattr(mj, "vol_file", lambda path: (len(held[path][0]), held[path][1]) if path in held else None)
    monkeypatch.setattr(mj, "_vol_read", lambda path: reads.append(path) or held[path][0])
    return SimpleNamespace(held=held, reads=reads)


def test_a_modal_jobs_file_is_fetched_when_it_is_saved_and_again_when_it_changed(project, volume):
    said = f"{mj.REMOTE_ROOT}/k1/m/a.flac"
    job = _job(project, said, "/tmp/b.flac", run_key="k1", entry="python gen.py", outputs=str(mj.out_dir(project, "k1")))
    with pytest.raises(job_files.NoFile, match="not on the Modal volume yet"):
        job_files.find(project, job, said)
    for now, state in (((b"half", 5), "running"), ((b"the whole of it", 7), "succeeded"), ((b"the other of it", 9), "succeeded")):
        volume.held["jobs/k1/m/a.flac"] = now  # still being written, then whole, then written over at the same size
        assert job_files.find(project, {**job, "state": state}, said).read_bytes() == now[0]
    job_files.find(project, job, said)
    job_files.find(project, job, said, fresh=False)
    assert len(volume.reads) == 3
    with pytest.raises(job_files.NoFile, match="stayed in its container"):
        job_files.find(project, job, "/tmp/b.flac")


def test_a_modal_jobs_file_that_is_already_here_opens_without_modal(project, volume, monkeypatch):
    out = _local(project, "s.txt", b"mine")
    job = _job(project, "s.txt", "z" * 300 + ".wav", "gone.wav", run_key="k1", entry="x", state="succeeded", outputs=str(out))
    assert job_files.find(project, job, "s.txt").read_bytes() == b"mine" and not job_files.trouble(project, job, "s.txt", ask=True)
    volume.held["jobs/k1/s.txt"] = (b"there", 3)
    assert job_files.find(project, job, "s.txt").read_bytes() == b"there"
    volume.held.clear()  # the volume was cleaned: the copy fetched before
    assert job_files.find(project, job, "s.txt").read_bytes() == b"there"

    def offline(path):
        raise OSError("no network")

    for said in ("z" * 300 + ".wav", "gone.wav"):
        with pytest.raises(job_files.NoFile):
            job_files.find(project, job, said)
    monkeypatch.setattr(mj, "vol_file", offline)
    assert job_files.find(project, job, "s.txt").read_bytes() == b"there"


def test_the_agent_hears_that_a_file_never_reached_the_output_folder(project, volume):
    job = _job(project, "clips/a.wav", run_key="k1", entry="x", state="succeeded")
    assert "not in $OT_OUT on the Modal volume" in views.look(project, job, "Its graphs at the end:")
    volume.held["jobs/k1/clips/a.wav"] = (b"x", 1)
    assert "Modal volume" not in views.look(project, job, "Its graphs at the end:")


def test_a_graph_says_which_file_each_mark_opens_and_the_agent_hears_when_none_can(project, volume):
    said = f"{mj.REMOTE_ROOT}/k1/a.flac"
    job = _job(project, said, run_key="k1", entry="x")
    table = [{"kind": "table", "columns": ["secs"], "open": "file"}]
    g, t = views.resolve(project, job, [*VIEW, *table])["graphs"]
    assert g["rows"][0]["_file"] == [job["id"], said] and t["files"] == [[job["id"], said]] and not g["facts"]
    away = _job(project, "/tmp/a.flac", run_key="k2", entry="x")
    assert any("outside $OT_OUT" in f for f in views.resolve(project, away)["graphs"][0]["facts"])


def test_live_plays_a_part_of_a_clip_and_never_runs_a_page(live):
    c = live.client(live.proj)
    view = [{"kind": "points", "x": "n", "y": "a", "open": "file"}]
    r = c.post("/api/outside/call", {"name": "job_command", "input": {"title": "x", "view": view, "command": (
        "printf 0123456789 > $OT_OUT/a.wav; echo '<script>1</script>' > $OT_OUT/p.html; "
        "echo OPENTRAIN_METRIC a=1 file=a.wav; echo OPENTRAIN_METRIC a=2 file=p.html")}})
    jid = r["output"].split("job ")[1].split(" ")[0]
    c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid, "timeout": 30}})
    about = c.get(f"/api/job/{jid}/file?path=a.wav&about=1")
    assert about["kind"] == "audio" and about["bytes"] == 10

    def get(path, **headers):
        auth = base64.b64encode(f"opentrain:{live.password}".encode()).decode()
        return urllib.request.urlopen(urllib.request.Request(
            f"{live.url}/api/job/{jid}/file?path={path}&directory={quote(str(live.proj))}",
            headers={"Authorization": f"Basic {auth}", **headers}))

    r = get("a.wav", Range="bytes=2-4")
    assert r.status == 206 and r.headers["Content-Type"] == "audio/wav" and r.read() == b"234"
    r = get("p.html")
    assert r.headers["Content-Type"].startswith("text/plain") and r.headers["X-Content-Type-Options"] == "nosniff"
    with pytest.raises(urllib.error.HTTPError, match="404"):
        get("b.wav")
