"""The weekly framework version check: what it tracks, how it compares versions, and the issues it opens,
against a fake PyPI and a fake ``gh``."""

from __future__ import annotations

import json
import types

from opentrain.recipes.frameworks import tracked as tr


def test_it_tracks_every_integration_at_the_version_its_code_names():
    by = {t.package: t for t in tr.tracked()}
    assert set(by) >= {"tinker", "river-client", "trl", "openpipe-art", "skyrl-train", "skyrl-gym"}
    assert "vllm" not in by  # TRL decides which vLLM it supports
    from opentrain.recipes.frameworks import art, skyrl, trl

    assert f"trl[vllm,peft]=={by['trl'].version}" in trl.FRAMEWORK.pins  # one place to change a pin
    assert f"openpipe-art[backend]=={by['openpipe-art'].version}" in art.FRAMEWORK.pins
    assert f"skyrl-train[vllm]=={by['skyrl-train'].version}" in skyrl.FRAMEWORK.pins
    for t in by.values():
        assert t.docs.startswith("https://") and t.files


def test_versions_compare_as_numbers_and_pre_releases_are_ignored():
    assert tr.version_key("0.10.0") > tr.version_key("0.9.9")
    assert tr.version_key("1.0.0rc1") is None and tr.version_key("2.0.dev3") is None
    t = tr.Tracked("x", "x", "1.18.2", "https://docs", ("f.py",))
    assert tr.behind(t, "1.19.0") and not tr.behind(t, "1.18.2") and not tr.behind(t, "2.0.0rc1")


def test_the_report_names_what_is_behind_and_survives_an_unreachable_package():
    def fetch(package):
        if package == "skyrl-gym":
            raise OSError("down")
        return {"trl": "9.0.0"}.get(package) or next(t.version for t in tr.tracked() if t.package == package)

    stale, lines = tr.check(fetch)
    assert [(t.package, v) for t, v in stale] == [("trl", "9.0.0")]
    assert any(line.startswith("? skyrl-gym") for line in lines)


class FakeGh:
    def __init__(self, issues):
        self.issues, self.calls = issues, []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd[1:])
        out = json.dumps(self.issues) if cmd[1:3] == ["issue", "list"] else ""
        return types.SimpleNamespace(stdout=out)


def test_one_issue_per_package_opened_commented_or_left_alone():
    t = tr.Tracked("trl", "trl", "1.18.2", "https://huggingface.co/docs/trl", ("src/opentrain/recipes/frameworks/trl.py",))
    gh = FakeGh([])
    assert tr.open_issues([(t, "1.19.0")], gh) == ["opened: Framework update: trl (1.18.2 -> 1.19.0)"]
    create = next(c for c in gh.calls if c[:2] == ["issue", "create"])
    body = create[create.index("--body") + 1]
    assert "**1.19.0**" in body and "https://huggingface.co/docs/trl" in body and "Read the docs" in body
    assert "--label" in create and tr.LABEL in create

    same = FakeGh([{"number": 7, "title": "Framework update: trl", "body": body, "comments": []}])
    assert tr.open_issues([(t, "1.19.0")], same)[0].startswith("unchanged")
    assert not any(c[:2] in (["issue", "create"], ["issue", "comment"]) for c in same.calls)

    newer = FakeGh([{"number": 7, "title": "Framework update: trl", "body": body, "comments": []}])
    assert tr.open_issues([(t, "1.20.0")], newer)[0].startswith("commented")
    assert ["issue", "comment", "7"] == next(c for c in newer.calls if c[:2] == ["issue", "comment"])[:3]

    assert tr.open_issues([], FakeGh([])) == []  # nothing stale: no gh calls at all
