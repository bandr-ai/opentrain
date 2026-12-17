"""Research goes deep and filing takes what the agent wrote: web search that finds results, model cards searched,
GitHub signed by gh's login, links in any common form, alternatives under any key names, no length limits."""

from __future__ import annotations

import pytest

from opentrain.recipes import design as D
from opentrain.recipes import research as R
from tests.test_recipe_design import RECIPE

# ------------------------------------------------------------------ filing takes what was written


@pytest.mark.parametrize("raw, want", [
    ("arXiv:2610.17205", "https://arxiv.org/abs/2610.17205"),
    ("2610.17205v2", "https://arxiv.org/abs/2610.17205v2"),
    ("arxiv.org/pdf/2610.02076", "https://arxiv.org/abs/2610.02076"),
    ("doi:10.1145/3442188.3445922", "https://doi.org/10.1145/3442188.3445922"),
    ("huggingface.co/Qwen/Qwen3.5-4B", "https://huggingface.co/Qwen/Qwen3.5-4B"),
    ("Qwen/Qwen3.5-4B", "https://huggingface.co/Qwen/Qwen3.5-4B"),
    ("Said: use the 4B model", "said:use the 4B model"),
    ("https://example.com/a", "https://example.com/a"),
])
def test_a_link_in_any_common_form_is_read_as_the_page_it_names(raw, want):
    assert D.normalize_link(raw) == want


def test_a_dataset_id_is_its_dataset_page_and_a_note_is_still_refused():
    r = D.check({**RECIPE, "datasets": [{**RECIPE["datasets"][0], "url": "org/support-calls"}]})
    assert r.datasets[0].url == "https://huggingface.co/datasets/org/support-calls"
    with pytest.raises(D.RecipeError, match="https://…"):
        D.check({**RECIPE, "sources": [{"claim": "c", "url": "my notes from last week"}]})


def test_alternatives_are_taken_under_any_key_names_and_as_sentences():
    r = D.check({**RECIPE, "alternatives": [
        {"name": "RAG over the docs", "why": "no gain on style"},
        {"option": "Full fine-tune", "why_not": "4x the cost"},
        "A cross-encoder reranker: scores pairs, not two options at once",
        {"approach": "Prompting", "cost": "free", "verdict": "too slow"},
        {"weird_key": "kept as text"}]})
    a = r.alternatives
    assert a[0] == {"option": "RAG over the docs", "why_not": "no gain on style"}
    assert a[1] == {"option": "Full fine-tune", "why_not": "4x the cost"}
    assert a[2]["option"].startswith("A cross-encoder") and a[2]["why_not"] == ""
    assert a[3]["option"] == "Prompting" and "too slow" in a[3]["why_not"] and "cost: free" in a[3]["why_not"]
    assert a[4]["option"] == "weird_key: kept as text"
    assert "- A cross-encoder reranker" in D.render(r)


def test_a_mix_in_words_is_share_1_and_the_words_are_kept_as_a_note():
    sft = {**RECIPE, "how": "", "data_steps": [], "training": {"method": "sft", "why": "x"},
           "data_recipe": {"filters": ["dedup"], "mix": {"a": "20000 queries from v1.1, 1000 held out"}}}
    r = D.check(sft)
    assert r.data_recipe["mix"] == {"a": 1}
    assert r.data_steps == ["a: 20000 queries from v1.1, 1000 held out"]
    assert "Data notes (not run by OpenTrain)" in D.render(r)


def test_no_field_has_a_length_limit_and_the_card_folds_long_text():
    long = "This sentence says one thing about the recipe. " * 30
    r = D.check({**RECIPE, "how": long, "eval": long, "gaps": long, "datasets": [
        {**RECIPE["datasets"][0], "license": None, "size": None}]})
    assert r.how == long.strip() and r.datasets[0].size == ""
    html = "".join(b.get("html", "") for b in D.page(r)["blocks"])
    assert '<details class="rc-more"><summary>more</summary>' in html and "licence" not in html
    head, rest = D._lead(long)
    assert len(head) <= D.LEAD + 100 and head.endswith(".") and (head + " " + rest).strip() == long.strip()


# ------------------------------------------------------------------ web search finds results


def test_brave_redirect_stubs_are_read_for_their_real_link():
    page = b'<a class="destination svelte-1" href="https://real.example/post?a=1&amp;b=2">x</a>'
    rows = [{"title": "T", "url": "http:///go/v1/abc", "snippet": ""},
            {"title": "U", "url": "https://kept.example/", "snippet": ""},
            {"title": "V", "url": "http:///go/v1/dead", "snippet": ""}]
    got = R._unbrave(rows, 5, get=lambda url, timeout=8: page if url.endswith("/abc") else b"<html></html>")
    assert [r["url"] for r in got] == ["https://real.example/post?a=1&b=2", "https://kept.example/"]


def test_the_local_searxng_is_asked_for_the_engines_that_answer():
    from opentrain.recipes import searxng

    seen = []
    R._searxng(searxng.LOCAL, "q", 3, get=lambda url: seen.append(url) or {"results": []}, page=lambda *a, **k: b"")
    assert "&engines=" in seen[0] and "brave" in seen[0] and seen[0].endswith("&format=json")
    R._searxng("http://10.0.0.5:8080", "q", 3, get=lambda url: seen.append(url) or {"results": []})
    assert "&engines=" not in seen[1]  # the person's own SearXNG keeps its own engines


def test_when_every_engine_finds_nothing_claude_codes_web_search_is_asked():
    refused = lambda url: b"<html>are you a robot</html>"  # noqa: E731
    rows = R._open_web("grpo", 5, get=refused, base="",
                       last=lambda q, n: [{"title": "A", "url": "https://a.example/", "snippet": ""}])
    assert [r["url"] for r in rows] == ["https://a.example/"]
    assert any(e.startswith("duckduckgo:") for e in rows.notes)


def test_claude_web_reads_the_links_its_web_search_returned(monkeypatch):
    import json
    import subprocess

    monkeypatch.setenv("OPENTRAIN_CLAUDE_WEB", "on")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude")
    events = [{"type": "user", "tool_use_result": {"query": "q", "results": [
        {"tool_use_id": "s1", "content": [{"title": "Paper", "url": "https://arxiv.org/abs/2610.17205"},
                                          {"title": "Bad", "url": "not a link"}]}, "a summary"]}},
        {"type": "result", "subtype": "success"}]

    def run(argv, **kw):
        assert argv[argv.index("--tools") + 1] == "WebSearch" and "q" in argv[2]
        assert 'allowed_domains ["x.com"]' in argv[2] if "x.com" in argv[2] else True
        return subprocess.CompletedProcess(argv, 0, "\n".join(map(json.dumps, events)), "")

    monkeypatch.setattr(subprocess, "run", run)
    assert R._claude_web("q", 5) == [{"title": "Paper", "url": "https://arxiv.org/abs/2610.17205", "snippet": ""}]
    R._claude_web("q", 5, ("x.com",))


def test_x_and_reddit_keep_only_their_own_sites(monkeypatch):
    rows = R.Rows([{"title": "a", "url": "https://x.com/lab/status/1", "snippet": ""},
                   {"title": "b", "url": "https://stackoverflow.com/a/1", "snippet": ""}], ["note"])
    monkeypatch.setattr(R, "_open_web", lambda q, n, get=None: rows)
    monkeypatch.setattr(R, "_nitter", lambda q, n, get=None: [])
    monkeypatch.setattr(R, "_claude_web", lambda q, n, domains=(): [
        {"title": "c", "url": "https://old.reddit.com/r/ml/comments/1/", "snippet": ""},
        {"title": "d", "url": "https://www.reddit.com/r/ml/", "snippet": ""}])
    assert [r["url"] for r in R._x("q", 5)][0] == "https://x.com/lab/status/1"
    monkeypatch.setattr(R, "_reddit_archive", lambda q, n, get=None: (_ for _ in ()).throw(RuntimeError("busy")))
    monkeypatch.setattr(R, "_reddit_web", lambda q, n: [])
    got = R._reddit("decision model", 5)  # the archive is busy, Yandex found none: Claude Code's reddit posts
    assert [r["url"] for r in got] == ["https://old.reddit.com/r/ml/comments/1/"]
    assert any("busy" in x for x in got.notes)


def test_reddit_is_searched_in_the_archive_by_title_across_ml_subreddits(monkeypatch):
    asked = []

    def arctic(url, get=None):
        asked.append(url)
        sub = url.split("subreddit=")[1].split("&")[0]
        return {"data": [{"id": f"a{len(asked)}", "title": f"A decision model in {sub}", "subreddit": sub,
                          "score": len(asked), "num_comments": 1, "created_utc": 1795897498, "selftext": "body"}]}

    monkeypatch.setattr(R, "_arctic_get", arctic)
    monkeypatch.setattr(R, "_reddit_web", lambda q, n: [])
    rows = R._reddit("decision model fine-tune", 5)
    assert len(asked) == len(R.REDDIT_SUBS) and all("title=decision%20model" in u for u in asked)  # the phrase, not "decision fine-tune"
    assert rows[0]["url"] == f"https://www.reddit.com/r/{R.REDDIT_SUBS[-1]}/comments/a3/"  # most upvoted first
    assert rows[0]["thread"] == "reddit:a3" and rows[0]["updated"].startswith("2026-")


def test_a_busy_archive_falls_back_to_its_newest_posts_filtered_by_title(monkeypatch):
    def arctic(url, get=None):
        if "title=" in url:
            raise RuntimeError("HTTP Error 422: Timeout. Maybe slow down a bit")
        return {"data": [{"id": "k1", "title": "Fine-tuning a decision model on pairs", "score": 9, "created_utc": 1795897498},
                         {"id": "k2", "title": "My cat", "score": 99, "created_utc": 1795897498}]}

    monkeypatch.setattr(R, "_arctic_get", arctic)
    rows = R._reddit_archive("decision model fine-tune", 5)
    assert {r["thread"] for r in rows} == {"reddit:k1"} and not rows.notes


def test_reddit_threads_from_yandex_are_named_by_their_address(monkeypatch):
    from opentrain.recipes import searxng

    asked = []

    def sx(base, q, n, get=None, page=None, engines=None):
        asked.append((q, engines))
        return R.Rows([{"title": "Link to reddit.com", "snippet": "",
                        "url": "https://www.reddit.com/r/LocalLLaMA/comments/1abc/grpo_on_a_decision_model/"},
                       {"title": "Link", "snippet": "", "url": "https://www.reddit.com/r/LocalLLaMA/"},
                       {"title": "Link", "snippet": "", "url": "https://old.reddit.com/r/LocalLLaMA/comments/1ABC/"}])

    monkeypatch.setattr(searxng, "address", lambda **k: searxng.LOCAL)
    monkeypatch.setattr(R, "_searxng", sx)
    rows = R._reddit_web("a decision model with grpo", 5)
    assert asked == [("site:reddit.com decision model grpo", "yandex")]
    assert [r["title"] for r in rows] == ["r/LocalLLaMA: grpo on a decision model"]  # the post once, no subreddit page
    assert rows[0]["thread"] == "reddit:1abc"


def test_x_is_searched_on_nitter_two_words_then_one(monkeypatch):
    monkeypatch.setattr(R, "_nitter_at", {"last": 0.0, "blocked_until": 0.0})
    monkeypatch.setattr(R, "_NITTER_GAP", 0.0)
    asked = []
    feed = (b"<rss><channel><item><title>t</title><description><![CDATA[<p>GRPO on a 4B model works</p>]]></description>"
            b"<pubDate>Tue, 15 Dec 2026 10:00:00 GMT</pubDate><link>https://ruf.st/lab/status/77#m</link></item>"
            b"<item><title>off</title><description>lunch</description><link>https://ruf.st/a/status/78#m</link></item>"
            b"</channel></rss>")

    def get(url, timeout=20):
        asked.append(url)
        return b"<rss></rss>" if len(asked) == 1 else feed

    rows = R._nitter("grpo training for small models", 5, get)
    assert "q=grpo%20training" in asked[0] and asked[1].endswith("q=grpo")
    assert [(r["url"], r["updated"]) for r in rows] == [("https://x.com/lab/status/77", "2026-12-15")]
    monkeypatch.setattr(R, "_open_web", lambda *a, **k: pytest.fail("asked the web"))
    monkeypatch.setattr(R, "_nitter", lambda q, n, get=None: [dict(rows[0], url=f"https://x.com/a/status/{i}") for i in range(3)])
    assert len(R._x("grpo", 3)) == 3  # enough from Nitter: the web is not asked


def test_bluesky_posts_with_talk_come_first():
    import json

    page = {"posts": [
        {"uri": "at://did:plc:1/app.bsky.feed.post/aaa", "author": {"handle": "bot.bsky.social"},
         "record": {"text": "New decision model upload", "createdAt": "2026-12-10T00:00:00Z"}, "likeCount": 0},
        {"uri": "at://did:plc:2/app.bsky.feed.post/bbb", "author": {"handle": "lab.bsky.social"},
         "record": {"text": "What we learned training a decision model", "createdAt": "2026-12-11T00:00:00Z"},
         "replyCount": 4, "repostCount": 2, "likeCount": 30},
        {"uri": "at://did:plc:3/app.bsky.feed.post/ccc", "author": {"handle": "c.bsky.social"},
         "record": {"text": "lunch"}}]}
    rows = R._bluesky("decision model", 5, get=lambda url, timeout=20: json.dumps(page).encode())
    assert [r["url"] for r in rows] == ["https://bsky.app/profile/lab.bsky.social/post/bbb",
                                        "https://bsky.app/profile/bot.bsky.social/post/aaa"]
    assert "bluesky" in R.PRACTICE and "_talk" not in rows[0]


def test_an_x_post_reads_from_xs_embed_service_when_fxtwitter_is_down():
    def get(url):
        if "fxtwitter" in url:
            raise RuntimeError("503")
        return {"text": "Main post", "favorite_count": 3, "created_at": "d", "user": {"screen_name": "lab"}}

    assert R._tweet("lab", "9", get).startswith("@lab · d · 3 likes\nMain post")


def test_blogs_come_from_substack_newest_first():
    import json

    page = {"results": [
        {"title": "Old", "canonical_url": "https://a.substack.com/p/old", "post_date": "2026-01-02T00:00:00Z",
         "subtitle": "s", "publishedBylines": [{"name": "Ann"}], "reaction_count": 5},
        {"title": "New", "canonical_url": "https://b.substack.com/p/new", "post_date": "2026-12-15T00:00:00Z"},
        {"title": "No link", "canonical_url": None}]}
    rows = R._blogs("decision model", 5, get=lambda url, timeout=20: json.dumps(page).encode())
    assert [r["title"] for r in rows] == ["New", "Old"] and rows[1]["snippet"] == "Ann · s"
    assert "blogs" in R.PRACTICE


def test_an_x_post_reads_with_its_thread_and_top_replies():
    def get(url):
        assert "/2/conversation/9" in url
        return {"status": {"id": "9", "text": "Main post", "likes": 10, "created_at": "d",
                           "author": {"screen_name": "lab"}},
                "thread": [{"id": "9", "text": "Main post"}, {"id": "10", "text": "Part two"}],
                "replies": [{"text": "meh", "likes": 1, "author": {"screen_name": "a"}},
                            {"text": "great", "likes": 50, "author": {"screen_name": "b"}}]}

    text = R._tweet("lab", "9", get)
    assert text.startswith("@lab") and "Thread:\nPart two" in text
    assert text.index("[50] @b: great") < text.index("[1] @a: meh")


def test_a_search_waits_for_the_local_searxng_to_come_up(monkeypatch):
    from opentrain.recipes import searxng

    monkeypatch.delenv("OPENTRAIN_SEARXNG")
    monkeypatch.setattr(searxng, "_state", {"ready": False, "starting": False, "failed_at": 0.0, "why": None,
                                            "proc": None})

    real = searxng.threading.Thread

    class Later:
        def __init__(self, target, **kw):
            self.target = target

        def start(self):
            import time

            def up():
                time.sleep(0.3)
                searxng._state.update(ready=True, starting=False)

            real(target=up, daemon=True).start()

    monkeypatch.setattr(searxng.threading, "Thread", Later)
    assert searxng.address() is None  # the server's start: never waits
    assert searxng.address(wait=5) == searxng.LOCAL  # a search: waits for it


# ------------------------------------------------------------------ GitHub and the Hub


def test_github_is_signed_with_the_gh_login_when_there_is_no_token(monkeypatch):
    import subprocess

    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr(R, "_GH_TOKEN", [])
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gh")
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "gho_abc\n", ""))
    assert R.github_token() == "gho_abc"
    monkeypatch.setenv("GITHUB_TOKEN", "env_tok")
    assert R.github_token() == "env_tok"


def test_model_cards_are_searched_by_what_they_say(monkeypatch):
    from opentrain.recipes import models

    hit = {"name": "lab/decider-4b", "likes": 3, "updatedAt": 1791599440643,
           "tags": "transformers, safetensors, qwen3_5, decision-model, jev, en, dataset:lab/bank, "
                   "base_model:Qwen/Qwen3.5-4B, base_model:finetune:Qwen/Qwen3.5-4B, license:apache-2.0",
           "formatted": {"fileContent": [{"text": "A one-pass "}, {"text": "decision", "type": "highlight"},
                                         {"text": " model."}]}}
    seen = []
    monkeypatch.setattr(models, "_fetch", lambda url, timeout=15: seen.append(url) or {"hits": [hit]})
    [c] = models.search_cards("decision model", 5)
    assert "full-text" in seen[0] and "type=model" in seen[0]
    assert c["id"] == "lab/decider-4b" and c["base_model"] == ["Qwen/Qwen3.5-4B"] and c["datasets"] == ["lab/bank"]
    assert "decision-model" in c["tags"] and "transformers" not in c["tags"] and c["card"] == "A one-pass decision model."


def test_an_openreview_forum_behind_a_browser_check_is_read_through_its_search(monkeypatch):
    monkeypatch.setattr(R, "_OR_PAPERS", {})
    forum = {"forum": "F1", "id": "F1", "content": {"title": {"value": "Autoregressive Direct Preference Optimization"},
                                                     "abstract": {"value": "We propose ADPO, a variant of DPO."},
                                                     "venue": {"value": "Submitted to ICLR 2026"}}}
    review = {"forum": "F1", "id": "r1", "content": {"rating": {"value": "4: below"}, "weaknesses": {"value": "Weak."}}}
    other = {"forum": "F2", "id": "r2", "content": {"rating": {"value": "8"}}}
    asked = []

    def get(url, **kw):
        asked.append(url)
        if "notes?forum=" in url:
            raise RuntimeError("HTTP Error 403: ChallengeRequiredError")
        if "source=forum" in url:
            return {"notes": [forum]}
        return {"notes": [review, other]} if "ADPO" in url else {"notes": []}

    assert "Search for the paper" in R._read_openreview("F1", get)["note"]  # nothing known about it yet
    R._openreview("autoregressive dpo", 3, get)
    out = R._read_openreview("F1", get)
    assert out["title"] == "Autoregressive Direct Preference Optimization" and out["ratings"] == ["4"]
    assert out["weaknesses"] == ["Weak."] and "some may be missing" in out["note"]
    assert any("term=ADPO" in u and "source=reply" in u for u in asked)


def test_thin_web_results_are_topped_up_by_claude_codes_web_search():
    one = lambda url: {"results": [{"title": "GRPO", "url": "https://t.example/a", "content": ""}]}  # noqa: E731
    rows = R._open_web("grpo", 5, get=lambda url: b"<html>are you a robot</html>", base="http://10.0.0.5:8080",
                       searx=one, last=lambda q, n: [{"title": "T", "url": "https://t.example/a/", "snippet": ""},
                                                     {"title": "A", "url": "https://a.example/", "snippet": ""}])
    assert [r["url"] for r in rows] == ["https://t.example/a", "https://a.example/"]  # the shared link once


def test_x_keeps_posts_not_profiles_and_ddg_is_skipped_after_a_timeout(monkeypatch):
    rows = R.Rows([{"title": "Qwen", "url": "https://x.com/Alibaba_Qwen", "snippet": ""},
                   {"title": "post", "url": "https://x.com/lab/status/12", "snippet": ""}])
    monkeypatch.setattr(R, "_open_web", lambda q, n, get=None: rows)
    monkeypatch.setattr(R, "_nitter", lambda q, n, get=None: [])
    monkeypatch.setattr(R, "_claude_web", lambda q, n, domains=(): [])
    assert [r["url"] for r in R._x("qwen", 5)] == ["https://x.com/lab/status/12"]
    monkeypatch.setattr(R, "_ddg_at", {"down_until": 0.0})

    def slow(url):
        raise TimeoutError("timed out")

    with pytest.raises(TimeoutError):
        R._ddg("q", 5, get=slow)
    with pytest.raises(RuntimeError, match="skipped"):
        R._ddg("q", 5, get=lambda url: pytest.fail("asked DuckDuckGo again"))


def test_searxng_settings_route_engines_through_warp_and_tor_and_keep_the_secret():
    from opentrain.recipes import searxng

    d = searxng._settings()
    (d / "settings.yml").write_text('use_default_settings: true\nserver:\n  secret_key: "old-secret"\n  limiter: false\n'
                                    "search:\n  formats: [html, json]\n")  # what an earlier OpenTrain wrote
    text = (searxng._settings(routes=True) / "settings.yml").read_text()
    assert searxng.MARK in text and 'secret_key: "old-secret"' in text and 'default_lang: "en-US"' in text
    assert "socks5h://127.0.0.1:1080" in text and "socks5h://c4:x@127.0.0.1:9050" in text
    assert "  - name: duckduckgo\n    network: tor\n    timeout: 6.0\n" in text
    assert "  - name: google cse\n    network: warp\n" in text
    direct = (searxng._settings(routes=False) / "settings.yml").read_text()
    assert "outgoing" not in direct and 'secret_key: "old-secret"' in direct
    mine = direct.replace(searxng.MARK + "\n", "") + "ui:\n  theme: simple\n"
    (d / "settings.yml").write_text(mine)
    assert (searxng._settings(routes=True) / "settings.yml").read_text() == mine  # the person's own: kept


@pytest.mark.parametrize("warp_up", [True, False])
def test_searxng_joins_warps_network_or_goes_direct_when_warp_cannot_start(monkeypatch, warp_up):
    from opentrain.recipes import searxng

    runs = []

    class Proc:
        stdin = None

        def poll(self):
            return None

    monkeypatch.setenv("OPENTRAIN_SEARXNG", "")
    monkeypatch.setattr(searxng.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(searxng, "_docker_up", lambda: True)
    monkeypatch.setattr(searxng, "_docker", lambda *a, **k: subprocess_result(a))
    monkeypatch.setattr(searxng, "_port_taken", lambda port: False)
    monkeypatch.setattr(searxng, "_pull", lambda image, what: None)
    monkeypatch.setattr(searxng, "_run", lambda name, args, image, cmd: runs.append((name, args)) or Proc())
    monkeypatch.setattr(searxng, "_running", lambda name, proc, s: warp_up)
    monkeypatch.setattr(searxng, "_answers", lambda base, timeout=3: True)
    monkeypatch.setattr(searxng, "_state", {**searxng._state, "ready": False, "starting": True, "sidecars": []})
    searxng._start()
    assert searxng._state["ready"] and searxng._state["routes"] is warp_up
    names = [n for n, _ in runs]
    sx = dict(runs)[searxng.NAME]
    if warp_up:
        assert names == [searxng.WARP_NAME, searxng.TOR_NAME, searxng.NAME]
        assert sx[:2] == ["--network", f"container:{searxng.WARP_NAME}"]
        assert f"127.0.0.1:{searxng.PORT}:8080" in dict(runs)[searxng.WARP_NAME]  # WARP holds the port
    else:
        assert names == [searxng.WARP_NAME, searxng.NAME] and sx[:2] == ["-p", f"127.0.0.1:{searxng.PORT}:8080"]
    assert ("outgoing" in (searxng._settings() / "settings.yml").read_text()) is warp_up


def subprocess_result(args):
    import subprocess

    return subprocess.CompletedProcess(args, 0, "", "")


def test_data_to_be_made_is_filed_with_how_it_is_made():
    r = D.check({**RECIPE, "datasets": [{"name": "synthetic-dev-speech", "url": "generated: LLM sentences + open TTS",
                                         "use": "train"}]})
    assert r.datasets[0].url == "generated:LLM sentences + open TTS"
    assert "made by the recipe: LLM sentences + open TTS" in D.render(r)
    r = D.check({**RECIPE, "datasets": [{"name": "heldout", "url": "built from the same tag", "use": "eval"}]})
    assert r.datasets[0].url == "generated:built from the same tag"


def test_a_link_followed_by_words_is_the_link_and_a_note():
    r = D.check({**RECIPE, "datasets": [{"name": "trl-docs", "use": "train",
                                         "url": "https://github.com/huggingface/trl (tag for 1.18.2: docs/source)"}],
                 "sources": [{"claim": "lr", "url": "https://arxiv.org/abs/2501.00001 (section 4)"}]})
    assert r.datasets[0].url == "https://github.com/huggingface/trl" and "tag for 1.18.2" in r.datasets[0].use
    assert r.sources[0].url == "https://arxiv.org/abs/2501.00001" and r.sources[0].claim == "lr (section 4)"


def test_mix_keys_find_the_dataset_they_mean_and_both_get_one_importable_name():
    r = D.check({**RECIPE, "datasets": [
        {"name": "danielrosehill/Tech-Sentences", "url": "https://huggingface.co/datasets/danielrosehill/Tech-Sentences"},
        {"name": "project:chats/claude-code", "url": "project:chats/claude-code"}],
        "data_recipe": {"mix": {"tech-sentences": 0.6, "project:chats/claude-code": 0.4}}})
    assert [d.name for d in r.datasets] == ["tech-sentences", "chats-claude-code"]
    assert r.data_recipe["mix"] == {"tech-sentences": 0.6, "chats-claude-code": 0.4}
    r = D.check({**RECIPE, "data_recipe": {"mix": {"librispeech-slice": 1}}})  # names no dataset: left to refuse
    assert r.data_recipe["mix"] == {"librispeech-slice": 1}


def test_a_repo_counts_as_seen_when_a_page_inside_it_was_read_and_made_data_needs_no_link(tmp_path):
    from opentrain.kernel.tools import recipe_design as RD
    from opentrain.kernel.tools.research import note_links
    from tests.test_recipe_design import _chat

    ctx = _chat(tmp_path)
    note_links(ctx, {"url": "https://github.com/huggingface/trl/releases"}, {"url": "https://github.com/huggingface/trl/releases"})
    r = D.check({**RECIPE, "data_steps": [], "how": "", "training": {"method": "sft", "why": "w"},
                 "datasets": [{"name": "trl", "url": "https://github.com/huggingface/trl"},
                              {"name": "synthetic", "url": "generated by an LLM from the docs"}],
                 "sources": [{"claim": "c", "url": "https://github.com/huggingface/trl/releases"}]})
    assert RD.unsourced(ctx, r, ctx.session_id) == []
    r2 = D.check({**RECIPE, "data_steps": [], "how": "", "training": {"method": "sft", "why": "w"},
                  "sources": [{"claim": "c", "url": "https://github.com/huggingface"}]})  # an org, not a repo read
    assert any("github.com/huggingface " in m for m in RD.unsourced(ctx, r2, ctx.session_id))
