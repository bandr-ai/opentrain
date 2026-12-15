"""A history is a profile and an eval first: what the person works on, and how much of their own data there is."""

from types import SimpleNamespace


def test_the_profile_says_what_the_person_works_on_and_how_much_of_their_own_data_there_is(tmp_path):
    from opentrain.kernel.state import write_jsonl
    from opentrain.kernel.tools import coding

    state = tmp_path / "state"
    (state / "traces").mkdir(parents=True)
    write_jsonl(state / "traces" / "index.jsonl", [
        {"trace": "a", "repo": "/r/api", "edits": 3, "requests": 2, "languages": {"go": 3}, "moments": {"pushback": 1}},
        {"trace": "b", "repo": "/r/api", "edits": 1, "requests": 1, "languages": {"go": 1, "docs": 1}},
        {"trace": "c", "repo": "/r/web", "edits": 2, "requests": 4, "languages": {"typescript": 2}},
        {"trace": "d", "repo": "/r/web", "edits": 0, "requests": 1}])
    write_jsonl(state / "traces" / "examples.jsonl", [{"meta": {"outcome": {"ended_well": True}}}, {"meta": {}}])
    ctx = SimpleNamespace(project=SimpleNamespace(state=state))
    p = coding.traces_profile(ctx)
    assert p["coding_sessions"] == 3 and p["languages"] == {"go": 4, "typescript": 2, "docs": 1}
    assert p["repos"][0] == {"repo": "/r/api", "sessions": 2, "requests": 3, "languages": {"go": 4, "docs": 1}}
    assert p["own_data"]["examples"] == 2 and p["own_data"]["ended_well"] == 1
    assert p["volume_sources"]["generated_tasks"] == ["go", "typescript"] and "note" not in p
    assert coding.languages_of(["a/b.py", "c.TSX", "Makefile"]) == {"python": 1, "typescript": 1, "other": 1}
