"""Retrieval for the recipe agent: what the 2026-12 02-trl run got wrong, on recorded inputs (``fixtures/research``:
Hugging Face's model list for "Qwen3.5" under both pipeline tags, a Qwen3.5-9B card, a DuckDuckGo anomaly page,
all captured 2026-12-16; the page and Hacker News samples follow the real pages' structure).

- a DOI read as an arXiv id (``arxiv:3791.36984`` from ``10.1145/3673791.3698415``);
- six Hacker News comments from one thread filling every practice slot, the web results dropped unsaid;
- an empty source, a refused one and a discarded one looking alike;
- the 9B card read as navigation and chat-template JSON;
- Qwen's own Qwen3.5 checkpoints missing from model search, and untagged GGUF copies called originals.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from opentrain.recipes import models
from opentrain.recipes import research as R

FIX = Path(__file__).parent / "fixtures" / "research"
DOI = "10.1145/3673791.3698415"


def _fix(name: str) -> str:
    return (FIX / name).read_text()


# ---------------------------------------------------------------- arXiv ids only where something says so

def test_a_doi_is_not_an_arxiv_id_anywhere_it_is_read():
    assert R._arxiv_id(DOI) is None and R._arxiv_id(f"https://doi.org/{DOI}") is None
    for s in ("2501.00001", "arXiv:2501.00001v2", "https://arxiv.org/abs/2501.00001v1", "http://arxiv.org/pdf/2501.00001",
              "https://huggingface.co/papers/2501.00001", "https://doi.org/10.48550/arXiv.2501.00001"):
        assert R._arxiv_id(s) == "2501.00001", s
    assert R.link_key(f"https://doi.org/{DOI}") == f"doi.org/{DOI}"
    assert R.link_key("https://arxiv.org/pdf/2501.00001v3") == "arxiv:2501.00001"
    assert "arxiv:3791.36984" not in R.links_in({"url": f"https://doi.org/{DOI}"})

    work = {"title": "Retrieval at SIGIR", "publication_year": 2024, "doi": f"https://doi.org/{DOI}",
            "ids": {"openalex": "https://openalex.org/W1", "doi": f"https://doi.org/{DOI}"}}
    row = R._openalex("q", 5, get=lambda url: {"results": [work]})[0]
    assert row["arxiv"] is None and row["id"] == f"https://doi.org/{DOI}"
    arx = {**work, "doi": "https://doi.org/10.48550/arxiv.2501.00001", "ids": {"doi": "https://doi.org/10.48550/arxiv.2501.00001"}}
    assert R._openalex("q", 5, get=lambda url: {"results": [arx]})[0]["id"] == "arxiv:2501.00001"

    calls = []

    def oa(url):
        calls.append(url)
        if "referenced_works" in url:
            return {"results": [{"id": f"https://openalex.org/W{i}", "referenced_works": ["https://openalex.org/W9"]}
                                for i in range(3)]}
        return {"results": [{**work, "id": "https://openalex.org/W9"}]}

    base = R.foundations([{"arxiv": f"2501.0000{i}"} for i in range(3)], get=oa)
    assert base[0]["arxiv"] is None and base[0]["url"] == f"https://doi.org/{DOI}"


# ---------------------------------------------------------------- practice leads stay diverse

def test_six_comments_from_one_thread_leave_room_for_a_later_relevant_result():
    hn = json.loads(_fix("hn_one_thread.json"))
    fetch = {"hn": lambda q, n: R._hn(q, n, get=lambda url: hn),
             "github": lambda q, n: [] if q == "q1" else [{"title": "huggingface/trl", "url": "https://github.com/huggingface/trl"}],
             "web": lambda q, n: [{"title": "Packing and short chats", "url": "https://blog.example/packing"}]}
    r = R.search(["q1", "q2"], sources=["hn", "github", "web"], fetch=fetch, limit=6)
    urls = [x["url"] for x in r["practice"]]
    assert "https://github.com/huggingface/trl" in urls and "https://blog.example/packing" in urls
    hns = [x for x in r["practice"] if x["source"] == "hn"]
    assert len(hns) == 1 and hns[0]["more_in_thread"] == 11  # one row per thread; the rest counted, not shown
    assert r["practice_repeats"] == 12  # and the web page both queries returned
    assert r["providers"]["hn"] == {"status": "ok", "returned": 12, "kept": 1}
    assert r["providers"]["github"]["status"] == "ok" and r["providers"]["github"]["kept"] == 1
    assert "thread" not in hns[0]


def test_leads_past_the_limit_are_each_listed_in_a_line():
    """Skydive chat, 2026-12-24: two searches found 210 and 156 links and showed 10 each. Skyfall's repo, the post
    on Kinglet and a 42,000-star clone were among the ones only counted."""
    rows = lambda s: lambda q, n: [{"title": f"{s} {q} {i}", "url": f"https://{s}.example/{q}/{i}"} for i in range(5)]  # noqa: E731
    r = R.search(["a", "b"], sources=["github", "web"], fetch={"github": rows("github"), "web": rows("web")}, limit=6)
    assert [x["source"] for x in r["practice"]] == ["github", "web"] * 3
    assert {s: len(x) for s, x in r["more_leads"].items()} == {"github": 7, "web": 7}
    shown = {x["url"] for x in r["practice"]} | {x.split()[-1] for xs in r["more_leads"].values() for x in xs}
    assert shown == {f"https://{s}.example/{q}/{i}" for s in ("github", "web") for q in "ab" for i in range(5)}
    assert r["providers"]["github"]["kept"] == 10  # both ways of showing it count
    assert R.link_key("https://web.example/b/4") in R.links_in(r)  # so a recipe may cite it


def test_a_leads_line_says_what_it_is_its_stars_and_its_link():
    repo = {"title": "PycKamil/skyfall", "url": "https://github.com/PycKamil/skyfall", "stars": 2351,
            "snippet": "Local computer use on the Neural Engine", "updated": "2026-12-24"}
    assert R._lead_line(repo) == ("Local computer use on the Neural Engine (2351 stars, 2026-12-24) "
                                  "https://github.com/PycKamil/skyfall")
    post = {"title": "@a: a 2B model\ndoes it", "url": "https://x.com/a/status/1", "snippet": "longer text"}
    assert R._lead_line(post) == "@a: a 2B model does it https://x.com/a/status/1"


def test_a_full_search_reaches_the_agent_whole():
    """Every lead of four queries is longer than what a tool result shows by default, and its middle was cut out."""
    import asyncio

    from opentrain.kernel import tool as K
    from opentrain.kernel.tools.research import tools

    search = next(t for t in tools() if t.name == "research_search")
    rows = lambda s: lambda q, n: [{"title": f"{s} {q} {'w' * 80} {i}", "url": f"https://{s}.example/{q}/{i}"}  # noqa: E731
                                   for i in range(10)]
    out = R.search(list("abcd"), sources=list(R.PRACTICE), limit=10, fetch={s: rows(s) for s in R.PRACTICE})
    fake = K.Tool("t", "", K.schema(), lambda ctx: out, permission=lambda a: [], max_output=search.max_output)
    text = asyncio.run(K.run(fake, types.SimpleNamespace(loop=None), {})).output
    assert len(text) > K.MAX_OUTPUT and json.loads(text)["more_leads"] == out["more_leads"]


def test_models_on_the_hub_are_searched_by_card_and_by_id():
    card = [{"id": "sahilmahendrakar/Kinglet-2B", "url": "https://huggingface.co/sahilmahendrakar/Kinglet-2B",
             "base_model": ["LiquidAI/d1-2B"], "tags": ["computer-use"], "card": "Runs Mac commands", "likes": 9}]
    ids = [{"id": "sahilmahendrakar/Kinglet-2B"}, {"id": "a/computer-use-2b", "likes": 3, "tags": ["mlx", "region:us"]}]
    rows = R._models("computer use agent", 5, get=lambda url: ids, cards=lambda q, limit: card)
    assert [r["title"] for r in rows] == ["sahilmahendrakar/Kinglet-2B", "a/computer-use-2b"]
    assert rows[0]["snippet"] == "on LiquidAI/d1-2B; computer-use; Runs Mac commands" and rows[1]["snippet"] == "mlx"

    def down(q, limit):
        raise OSError("HTTP 503")

    one = R._models("computer use agent", 5, get=lambda url: ids, cards=down)
    assert len(one) == 2 and one.notes == ["HTTP 503"]
    assert "models" in R.DEFAULT


# ---------------------------------------------------------------- empty, refused and discarded say so

def test_each_source_says_whether_it_answered_was_empty_refused_or_challenged():
    def boom(q, n):
        raise RuntimeError("HTTP Error 503: Service Unavailable")

    def ddg_check(q, n):
        return R._ddg(q, n, get=lambda url: _fix("ddg_anomaly.html").encode())

    def partly(q, n):
        if q == "q1":
            raise RuntimeError("timed out")
        return [{"title": "T", "url": "https://t.example/", "snippet": "x" * 30 + "…"}]

    r = R.search(["q1", "q2"], sources=["github", "hn", "web", "reddit"], limit=6,
                 fetch={"github": lambda q, n: [], "hn": boom, "web": ddg_check, "reddit": partly})
    p = r["providers"]
    assert p["github"] == {"status": "empty", "returned": 0, "kept": 0}
    assert p["hn"]["status"] == "failed" and "503" in p["hn"]["reason"] and p["hn"]["failed_queries"] == 2
    assert p["web"]["status"] == "challenge" and "anomaly page" in p["web"]["reason"]
    assert p["reddit"] == {"status": "ok", "returned": 1, "kept": 1, "reason": "timed out", "failed_queries": 1,
                           "clipped": 1}  # a partial success is still a success
    assert set(r["unavailable"]) == {"hn", "web", "reddit"}  # the old field, as before
    assert "github" not in r["unavailable"]


def test_duckduckgo_tells_a_bot_check_from_no_results_and_a_refusal():
    with pytest.raises(R.Challenge, match="DuckDuckGo refused an automated search: DuckDuckGo's anomaly page"):
        R._ddg("q", 5, get=lambda url: _fix("ddg_anomaly.html").encode())
    none = b'<html><div class="no-results">No results found for <b>zzqx</b>.</div></html>'
    assert R._ddg("zzqx", 5, get=lambda url: none) == []
    with pytest.raises(RuntimeError, match="no results list") as e:
        R._ddg("q", 5, get=lambda url: b"<html><body>Service temporarily down</body></html>")
    assert not isinstance(e.value, R.Challenge)  # zero hits alone is never called a challenge


def test_open_web_keeps_one_engine_and_notes_the_other_engines_check():
    searx = lambda url: {"results": [{"title": "GRPO", "url": "https://t.example/a", "content": ""}]}  # noqa: E731
    rows = R._open_web("grpo", 5, get=lambda url: _fix("ddg_anomaly.html").encode(), searx=searx,
                       base="http://127.0.0.1:8899")
    assert [r["url"] for r in rows] == ["https://t.example/a"] and "anomaly page" in rows.notes[0]
    with pytest.raises(R.Challenge):
        R._open_web("grpo", 5, get=lambda url: _fix("ddg_anomaly.html").encode(), base="")
    captcha = {"results": [], "unresponsive_engines": [["google", "CAPTCHA"], ["brave", "timeout"]]}
    with pytest.raises(R.Challenge, match="google"):
        R._searxng("http://127.0.0.1:8899", "q", 5, get=lambda url: captcha)
    assert R._searxng("http://127.0.0.1:8899", "q", 5, get=lambda url: {"results": []}) == []


# ---------------------------------------------------------------- model and dataset cards

def test_a_hugging_face_model_page_reads_as_its_raw_card():
    asked = []

    def get(url, timeout=20):
        asked.append(url)
        return _fix("hf_qwen3.5-9b_README.md").encode()

    text, via = R.read_page("https://huggingface.co/Qwen/Qwen3.5-9B", get=get)
    assert asked == ["https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/README.md"] and via == "hf-raw-card"
    assert text.startswith("---\nlibrary_name: transformers") and "Model Overview" in text
    assert R.unusable(text) is None and "chat_template" not in text

    asked.clear()
    R.read_page("https://huggingface.co/datasets/trl-lib/Capybara", get=get)
    assert asked == ["https://huggingface.co/datasets/trl-lib/Capybara/raw/main/README.md"]


def test_without_a_readme_the_hub_card_data_is_read_then_the_page():
    def no_readme(url, timeout=20):
        if url.endswith("README.md"):
            raise RuntimeError("HTTP Error 404: Not Found")
        return _fix("hf_model_page.html").encode()

    info = {"cardData": {"license": "apache-2.0", "base_model": ["acme/m-base"]}, "pipeline_tag": "text-generation",
            "tags": ["transformers", "base_model:finetune:acme/m-base"], "downloads": 12}
    text, via = R.read_page("https://huggingface.co/acme/m", get=no_readme, get_json=lambda url: info)
    assert via == "hf-card-data" and "license: apache-2.0" in text and "pipeline: text-generation" in text
    assert "base_model:finetune" not in text

    def hub_down(url):
        raise RuntimeError("HTTP Error 404")

    text, via = R.read_page("https://huggingface.co/acme/m", get=no_readme, get_json=hub_down)
    assert via == "direct" and text.startswith("Qwen3.5-9B")  # the page's own article, parsed


def test_a_page_is_parsed_before_clipping_so_attributes_and_scripts_never_fill_the_window():
    page = _fix("hf_model_page.html")
    text = R.page_text(page)
    assert text.startswith("Qwen3.5-9B\nThis repository contains model weights")
    assert "enable_thinking=False to the chat template & keep" in text and "The model's context length" in text
    for junk in ("im_start", "chat_template&quot;", "{%", "Log In", "Pricing", "hubConfig", "max-width", "TOS"):
        assert junk not in text, junk
    assert R.unusable(text) is None

    # no main or article (a missing section): the body without navigation, header or footer
    text = R.page_text(_fix("page_no_main.html"))
    assert text.startswith("Packing in TRL\nWhat packing does to short chats") and "TRL’s SFTTrainer" in text
    assert "quality — about a point" in text and "<5% of the time" in text
    for junk in ("Home", "Copyright", "not text", "b > c"):
        assert junk not in text, junk

    # the old regex cut tags at the first ">" inside a quoted attribute
    assert R._strip('<span data-props="{&quot;x&quot;: &quot;a > b&quot;}">kept</span>') == "kept"


def test_an_extract_with_no_prose_comes_back_with_a_warning_and_the_agent_decides(monkeypatch):
    shell = R.page_text(_fix("hf_card_shell.html"))
    assert "only" in R.unusable(shell)
    blob = json.dumps({"chat_template": "{%- for m in messages %}{{- '<|im_start|>' + m.role }}{%- endfor %}",
                       "pad_token": "<|endoftext|>", "architectures": ["Qwen3_5ForConditionalGeneration"]} | {
                       f"k{i}": [i, {"v": "x"}] for i in range(30)})
    assert "mostly code or data" in R.unusable(blob)

    from opentrain.kernel.tools import research as T

    monkeypatch.setattr(R, "read_page", lambda url: (blob, "direct"))
    out = T.page_read(None, "https://example.com/card")
    assert out["text"] == blob[:T.PAGE_CHARS] and "mostly code or data" in out["warning"]
    monkeypatch.setattr(R, "read_page", lambda url: (_fix("hf_qwen3.5-9b_README.md"), "hf-raw-card"))
    assert T.page_read(None, "https://huggingface.co/Qwen/Qwen3.5-9B")["text"].startswith("---")


def test_a_bot_check_page_read_directly_goes_to_the_reader():
    def get(url, timeout=20):
        if url.startswith("https://r.jina.ai/"):
            return b"Title: the post\n\nThe real text."
        return _fix("ddg_anomaly.html").encode()

    assert R.read_page("https://blog.example/post", get=get) == ("Title: the post\n\nThe real text.", "jina-reader")


def _no_reader(page: str):
    def get(url, timeout=20):
        if url.startswith("https://r.jina.ai/"):
            raise RuntimeError("HTTP 429")
        return page.encode()
    return get


def test_a_normal_page_that_names_a_captcha_in_its_config_is_read_directly():
    """#171 review: zh.wikipedia's config names ``hcaptcha``, and Cloudflare adds its ``challenge-platform`` script to
    pages it serves; a short article with either was called a bot check, then failed when Jina Reader did."""
    article = ("<html><head><title>机器学习 - 维基百科</title><script>RLCONF={\"wgHCaptchaSiteKey\":\"x\","
               "\"wgConfirmEditCaptchaNeeded\":[\"hcaptcha\"]};</script></head><body><main><p>"
               + "Machine learning studies algorithms that learn from data. " * 20 + "</p></main>"
               "<script src=\"/cdn-cgi/challenge-platform/scripts/jsd/main.js\"></script></body></html>")
    assert R.challenge(article) is None
    text, via = R.read_page("https://zh.wikipedia.org/wiki/x", get=_no_reader(article))
    assert via == "direct" and text.startswith("Machine learning studies")


def test_cloudflares_check_page_is_still_a_bot_check_and_said_so_when_the_reader_fails():
    cf = ("<!DOCTYPE html><html><head><title>Just a moment...</title><script>window._cf_chl_opt={cvId:'3'};"
          "</script></head><body><div class=\"main-wrapper\"><h1>example.org</h1><p>Verify you are human by "
          "completing the action below.</p><form id=\"challenge-form\" action=\"/?__cf_chl_f_tk=x\"></form>"
          "</div></body></html>")
    assert R.challenge(cf) == "Cloudflare's browser check"
    text, via = R.read_page("https://example.org/post", get=_no_reader(cf))
    assert via == "bot-check" and text.startswith("[Read directly: the page looked like a bot check (the site showed "
                                                  "Cloudflare's browser check) and Jina Reader failed (HTTP 429).]")
    assert "Verify you are human" in text


def test_a_page_with_its_text_is_read_directly_whatever_bot_check_markup_it_carries():
    """A 150-word article Cloudflare serves with ``cf-chl-`` markup, about captchas, was called a bot check by its
    markers; only a page whose text did not come through goes to Jina Reader."""
    article = ("<html><head><title>Why captchas fail</title></head><body><div class=\"cf-chl-widget\"></div><article>"
               + "<p>A captcha asks a reader to prove they are human, and solvers now pass most captcha tests.</p>" * 9
               + "</article></body></html>")
    assert R.challenge(article) == "Cloudflare's browser check"
    text, via = R.read_page("https://blog.example/captchas", get=_no_reader(article))
    assert via == "direct" and text.startswith("A captcha asks")

    cf = ("<!DOCTYPE html><html><head><title>Just a moment...</title></head><body><h1>www.example.com</h1><p>"
          "Verifying you are human. This may take a few seconds.</p><div id=\"challenge-stage\"></div><div>"
          "www.example.com needs to review the security of your connection before proceeding.</div></body></html>")

    def get(url, timeout=20):
        return b"Title: the post\n\nThe real text." if url.startswith("https://r.jina.ai/") else cf.encode()

    assert R.read_page("https://example.com/post", get=get) == ("Title: the post\n\nThe real text.", "jina-reader")


def test_prose_in_any_script_and_a_short_post_get_no_warning(monkeypatch):
    zh = "机器学习是人工智能的一个分支。它研究计算机如何从数据中学习规律，并利用这些规律对未知数据进行预测。" * 3
    assert R.unusable(zh) is None
    assert "only" in R.unusable("<script>" * 3) and "mostly code" in R.unusable("{a:[1,{b:'c'}]};" * 40)

    from opentrain.kernel.tools import research as T

    tweet = " ".join(["it is so good"] * 6)  # 24 words
    monkeypatch.setattr(R, "read_page", lambda url: (tweet, "fxtwitter"))
    assert "warning" not in T.page_read(None, "https://x.com/a/status/1")
    monkeypatch.setattr(R, "read_page", lambda url: (tweet, "direct"))
    assert "only 60 letters" in T.page_read(None, "https://blog.example/post")["warning"]


def test_a_non_ascii_path_is_fetched_percent_encoded(monkeypatch):
    seen = []

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def geturl(self):
            return seen[0]

        def read(self, n):
            return b"ok"

    monkeypatch.setattr(R._PUBLIC, "open", lambda req, timeout: seen.append(req.full_url) or Answer())
    assert R._get("https://zh.wikipedia.org/wiki/机器学习?a=b%20c") == b"ok"
    assert seen == ["https://zh.wikipedia.org/wiki/%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0?a=b%20c"]


# ---------------------------------------------------------------- Hacker News text

def test_hacker_news_snippets_are_plain_text():
    rows = R._hn("q", 6, get=lambda url: json.loads(_fix("hn_one_thread.json")))
    assert rows[0]["snippet"].startswith("> packing hurts short chats We saw the same with SFTTrainer: turn")
    assert rows[0]["title"] == "Comment on: Ask HN: What actually matters when fine-tuning with TRL?"
    assert rows[2]["snippet"] == "Same here & with LoRA rank 16."
    assert rows[4]["snippet"] == "We moved to TRL's docs recipe and it worked."
    assert all("<" not in r["snippet"] and "&" not in r["snippet"].replace("& with", "") for r in rows)
    assert {r["thread"] for r in rows} == {"hn:46100000"}


# ---------------------------------------------------------------- model search

def _hub(extra: dict[str, list[dict]] | None = None):
    asked = []

    def fetch(url, timeout=15):
        asked.append(url)
        task = "image-text-to-text" if "pipeline_tag=image-text-to-text" in url else "text-generation"
        return json.loads(_fix(f"hf_models_qwen3.5_{task}.json")) + (extra or {}).get(task, [])

    return fetch, asked


def test_model_search_finds_the_official_checkpoints_under_either_pipeline_tag(monkeypatch):
    untagged_gguf = {"id": "someone/Qwen3.5-9B-GGUF", "pipeline_tag": "text-generation", "downloads": 9_000_000,
                     "tags": []}  # no base_model tags, as some uploads carry none
    fetch, asked = _hub({"text-generation": [untagged_gguf]})
    monkeypatch.setattr(models, "_fetch", fetch)
    found = models.search("Qwen3.5", limit=10)
    assert any("pipeline_tag=text-generation" in u for u in asked)
    assert any("pipeline_tag=image-text-to-text" in u for u in asked)
    ids = [m["id"] for m in found]
    assert ids[:2] == ["Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B"]  # merged, then ranked by downloads
    assert set(ids) == {"Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B"}
    nine = found[0]
    assert nine["kind"] == "original" and nine["pipeline"] == "image-text-to-text" and nine["params_b"]

    every = {m["id"]: m for m in models.search("Qwen3.5", limit=50, originals=False)}
    assert every["someone/Qwen3.5-9B-GGUF"]["kind"] == "quantized"  # by its name, without any tag
    assert every["unsloth/Qwen3.5-9B-GGUF"] == {**every["unsloth/Qwen3.5-9B-GGUF"], "kind": "quantized",
                                                "of": "Qwen/Qwen3.5-9B"}
    assert every["txn545/Qwen3.5-122B-A10B-NVFP4"]["kind"] == "quantized"
    assert every["z-lab/Qwen3.5-9B-DFlash"] == {**every["z-lab/Qwen3.5-9B-DFlash"], "kind": "finetune"}

    monkeypatch.setattr(models, "_fetch", _hub()[0])
    models.search("Qwen3.5", task="text-generation")
    one = _hub()
    monkeypatch.setattr(models, "_fetch", one[0])
    models.search("Qwen3.5", task="image-text-to-text")
    assert len([u for u in one[1] if "pipeline_tag=" in u]) == 1  # a task named is the only one asked


def test_missing_lineage_is_unknown_and_listed_after_the_originals(tmp_path, monkeypatch):
    # the Hub flags no repo as a lab's own and none as a mirror: only its base_model tags say anything. A lab's
    # untagged base release and anyone's untagged re-upload are both unknown; a repo built on its own org's repo is
    # original, whatever its name (google/gemma-3-4b-it on google/gemma-3-4b-pt), one on another org's is a finetune
    rows = [{"id": "Qwen/Qwen3.5-9B", "tags": ["base_model:finetune:Qwen/Qwen3.5-9B-Base"]},
            {"id": "google/gemma-3-4b-it", "tags": ["base_model:finetune:google/gemma-3-4b-pt"]},
            {"id": "Qwen/Qwen3.5-9B-Base", "tags": []},
            {"id": "meta-llama/Llama-3.1-8B", "tags": []},
            {"id": "NousResearch/Meta-Llama-3.1-8B", "tags": []},
            {"id": "unsloth/Qwen3.5-9B", "tags": ["base_model:finetune:Qwen/Qwen3.5-9B"]},
            {"id": "unsloth/gemma-2b-it-bnb-4bit", "tags": ["base_model:quantized:unsloth/gemma-2b-it"]},
            {"id": "bartowski/Lexi-8B-GGUF", "tags": ["base_model:quantized:Orenguteng/Lexi-8B"]}]
    assert {r["id"]: models.lineage(r["id"], r["tags"]) for r in rows} == {
        "Qwen/Qwen3.5-9B": {"kind": "original", "of": "Qwen/Qwen3.5-9B-Base"},
        "google/gemma-3-4b-it": {"kind": "original", "of": "google/gemma-3-4b-pt"},
        "Qwen/Qwen3.5-9B-Base": {"kind": "unknown"}, "meta-llama/Llama-3.1-8B": {"kind": "unknown"},
        "NousResearch/Meta-Llama-3.1-8B": {"kind": "unknown"},
        "unsloth/Qwen3.5-9B": {"kind": "finetune", "of": "Qwen/Qwen3.5-9B"},
        "unsloth/gemma-2b-it-bnb-4bit": {"kind": "quantized", "of": "unsloth/gemma-2b-it"},
        "bartowski/Lexi-8B-GGUF": {"kind": "quantized", "of": "Orenguteng/Lexi-8B"}}
    for name in ("x/Qwen3.5-9B-GGUF", "x/Qwen3.5-9B-AWQ", "x/m-GPTQ-Int4", "x/m-NVFP4", "x/m-exl2-4.0bpw", "x/m-Q4_K_M"):
        assert models.lineage(name, [])["kind"] == "quantized", name
    assert models.lineage("x/plain-model", ["gguf"])["kind"] == "quantized"  # the library tag alone
    assert models.lineage("x/model-gguf-free", [])["kind"] == "quantized"

    only_unknown = [{"id": "someone/coder-7b", "author": "someone", "createdAt": "2025-01-02T00:00:00.000Z",
                     "tags": [], "downloads": 5, "likes": 1},
                    {"id": "someone/coder-7b-GGUF", "tags": [], "downloads": 9}]
    monkeypatch.setattr(models, "_fetch", lambda url, timeout=15: only_unknown if "text-generation" in url else [])
    found = models.search("coder")
    assert [(m["id"], m["kind"]) for m in found] == [("someone/coder-7b", "unknown")]
    with_one = [{"id": "lab/coder-7b", "tags": ["base_model:finetune:lab/coder-7b-base"], "downloads": 1},
                *only_unknown]
    monkeypatch.setattr(models, "_fetch", lambda url, timeout=15: with_one if "text-generation" in url else [])
    assert [(m["id"], m["kind"]) for m in models.search("coder")] == [("lab/coder-7b", "original"),
                                                                      ("someone/coder-7b", "unknown")]
    monkeypatch.setattr(models, "_fetch", lambda url, timeout=15: only_unknown if "text-generation" in url else [])

    from opentrain.kernel.project import Project
    from opentrain.kernel.tools.train import model_search

    p = Project(tmp_path)
    ctx = types.SimpleNamespace(project=p, session_id=p.store.create("session", {"title": "run"})["id"],
                                agent=types.SimpleNamespace(name="recipe"))
    out = model_search(ctx, query="coder", trainer="modal")
    assert [m["kind"] for m in out["models"]] == ["unknown"] and "kind: unknown" in out["note"]
    assert {k: out["models"][0][k] for k in ("author", "created", "downloads", "likes")} == {
        "author": "someone", "created": "2025-01-02", "downloads": 5, "likes": 1}  # what tells a mirror apart


def test_a_copy_of_earlier_weights_is_a_mirror_and_a_base_its_org_builds_on_is_original(tmp_path, monkeypatch):
    # the Hub stores files by content: a re-upload of a lab's weights holds the lab's sha256, uploaded later
    def repo(mid, created, tags=(), downloads=1, shards=(), total=8_030_261_248):
        return {"id": mid, "createdAt": f"{created}T00:00:00.000Z", "tags": list(tags), "downloads": downloads,
                "safetensors": {"total": total}, "shards": list(shards)}

    listed = [repo("NousResearch/Meta-Llama-3-8B", "2024-04-18", downloads=9, shards="ab"),
              repo("NousResearch/Hermes-2-Pro-Llama-3-8B", "2024-04-30",
                   ["base_model:finetune:NousResearch/Meta-Llama-3-8B"], 8, "hi"),
              repo("lab/m-8b", "2024-04-01", downloads=7, shards="c", total=7),
              repo("lab/m-8b-it", "2024-04-02", ["base_model:finetune:lab/m-8b"], 6, total=7),
              repo("meta-llama/Meta-Llama-3-8B", "2024-04-17", downloads=5, shards="ab"),
              repo("other/r1-distill", "2025-01-20", downloads=4, shards="r"),
              repo("ai2/tulu-8b", "2024-11-20", ["base_model:finetune:ai2/tulu-8b-dpo"], 3),
              # meta-llama renamed Meta-Llama-3.1-8B: the copy's name finds no original, the listing's sizes do
              repo("NousResearch/Meta-Llama-3.1-8B", "2024-07-24", downloads=2, shards="xy"),
              repo("meta-llama/Llama-3.1-8B", "2024-07-14", downloads=1, shards="xy"),
              repo("z/Meta-Llama-3-8B", "2024-05-01", shards="az")]  # changed some layers: shares one shard
    unlisted = [repo("x/m-8b", "2024-03-01", shards="d"),  # older, same name, other bytes
                repo("ai2/tulu-8b-dpo", "2024-11-01", ["base_model:finetune:ai2/tulu-8b-sft"]),
                repo("ai2/tulu-8b-sft", "2024-10-01", ["base_model:finetune:meta-llama/Llama-3.1-8B"])]
    hub = {r["id"]: r for r in listed + unlisted}
    asked = []

    def fetch(url, timeout=15):
        asked.append(url)
        q = dict(models.urllib.parse.parse_qsl(models.urllib.parse.urlsplit(url).query))
        if "pipeline_tag" in q:
            return listed if q["pipeline_tag"] == "text-generation" else []
        if "search" in q:
            return [r for r in hub.values() if r["id"].split("/")[1].lower() == q["search"]]
        if "filter" in q:  # base_model:finetune:<id> by its own org
            return []
        r = hub[models.urllib.parse.urlsplit(url).path.removeprefix("/api/models/")]
        return {**r, "siblings": [{"rfilename": f"model-{i}.safetensors", "lfs": {"sha256": h}}
                                  for i, h in enumerate(r["shards"])] + [{"rfilename": "config.json"}]}

    monkeypatch.setattr(models, "_fetch", fetch)
    every = {m["id"]: {k: m[k] for k in ("kind", "of") if k in m} for m in models.search("8b", originals=False)}
    assert every == {"NousResearch/Meta-Llama-3-8B": {"kind": "mirror", "of": "meta-llama/Meta-Llama-3-8B"},
                     "NousResearch/Hermes-2-Pro-Llama-3-8B": {"kind": "finetune", "of": "meta-llama/Meta-Llama-3-8B"},
                     "lab/m-8b": {"kind": "original"},  # lab/m-8b-it builds on it; the older x/m-8b's bytes differ
                     "lab/m-8b-it": {"kind": "original", "of": "lab/m-8b"},
                     "meta-llama/Meta-Llama-3-8B": {"kind": "unknown"},  # copied, but nothing of its org builds on it
                     "other/r1-distill": {"kind": "unknown"},
                     "ai2/tulu-8b": {"kind": "finetune", "of": "meta-llama/Llama-3.1-8B"},  # through its DPO and SFT
                     "NousResearch/Meta-Llama-3.1-8B": {"kind": "mirror", "of": "meta-llama/Llama-3.1-8B"},
                     "meta-llama/Llama-3.1-8B": {"kind": "unknown"}, "z/Meta-Llama-3-8B": {"kind": "unknown"}}
    assert [m["id"] for m in models.search("8b")] == [
        "lab/m-8b-it", "lab/m-8b", "meta-llama/Meta-Llama-3-8B", "other/r1-distill", "meta-llama/Llama-3.1-8B",
        "z/Meta-Llama-3-8B"]  # originals first, then unknowns; no mirror, no finetune
    looked = [u for u in asked if "blobs=true" in u or "search=" in u and "pipeline_tag" not in u]
    models.search("8b")
    assert [u for u in asked if "blobs=true" in u or "search=" in u and "pipeline_tag" not in u] == looked  # cached

    def down(url, timeout=15):
        if "pipeline_tag=text-generation" in url:
            return listed
        raise OSError("unreachable")

    monkeypatch.setenv("OPENTRAIN_HOME", str(tmp_path))  # nothing cached, and the Hub lists but answers nothing
    monkeypatch.setattr(models, "_fetch", down)  # else: the tags stand
    kinds = {m["id"]: m["kind"] for m in models.search("8b", originals=False)}
    assert kinds["NousResearch/Meta-Llama-3-8B"] == "unknown" and kinds["lab/m-8b"] == "unknown"


def test_a_card_of_benchmark_tables_is_read_as_the_card(monkeypatch):
    """A model card that is mostly benchmark tables is its evidence: read as is, never called unusable."""
    import types as _t

    from opentrain.kernel.tools import research as T

    card = "# M\n\nA base model.\n\n" + "\n".join(f"| bench{i} | 71.2 | 68.4 |" for i in range(60))
    assert R.unusable(card)  # the heuristic alone would warn
    monkeypatch.setattr(R, "read_page", lambda url: (card, "hf-raw-card"))
    monkeypatch.setattr(T, "_budgeted", lambda ctx, what, args, fn: fn())
    out = T.page_read(_t.SimpleNamespace(), "https://huggingface.co/x/m")
    assert out["text"].startswith("# M") and "warning" not in out


def test_a_hub_list_that_fails_is_said_not_dropped(monkeypatch):
    """One of the two Hub task lists failing used to vanish: the other's rows came back as if they were all."""
    from opentrain.recipes import models as M

    def hub(params, task):
        if task == "image-text-to-text":
            raise OSError("Hugging Face answered HTTP 503")
        return [{"id": "someone/Qwen3.5-9B-GGUF", "tags": ["gguf"], "downloads": 5}]

    monkeypatch.setattr(M, "_hub_models", hub)
    failed: list[str] = []
    M.search("Qwen3.5", failed=failed, originals=False)
    assert failed == ["the Hub's image-text-to-text list (Hugging Face answered HTTP 503)"]


def test_a_role_main_section_ends_at_its_own_closing_tag_so_the_footer_stays_out():
    """Sphinx and ReadTheDocs pages mark the content with <div role="main">: its </div> ends it."""
    body = " ".join(["The trainer packs sequences by default."] * 10)
    html = (f'<html><body><nav>Home Docs</nav><div class="wrap"><div role="main"><div><p>{body}</p></div></div>'
            '<footer>Copyright 2026 Built with Sphinx</footer></div></body></html>')
    text = R.page_text(html)
    assert "packs sequences" in text and "Sphinx" not in text and "Home Docs" not in text


# ---------------------------------------------------------------- one page reader

def _general(name):
    from opentrain.kernel.tools import general

    return next(t for t in general.tools() if t.name == name)


def _ctx():
    return types.SimpleNamespace(session_id=None, agent=None, project=types.SimpleNamespace(state=Path("/nonexistent")))


def test_webfetch_reads_a_post_the_way_research_page_does(monkeypatch):
    """Skydive chat, 2026-12-24: four X posts opened with `webfetch` came back as "JavaScript is not available",
    while `research page` reads each of them."""
    monkeypatch.setattr(R, "_tweet", lambda user, status, get=None: f"@{user}: the best use cases")
    out = _general("webfetch").execute(_ctx(), url="https://x.com/g/status/2135019374993940492")
    assert out["text"] == "@g: the best use cases" and out["via"] == "fxtwitter"


def test_an_article_comes_whole_and_a_long_page_never_loses_its_middle(monkeypatch):
    """OpenAI's Skydive post is 9,016 characters: 6,000 came back and the rest was never asked for. A 39,719-character
    README lost 9,719 characters out of its middle."""
    from opentrain.kernel import tool as K
    from opentrain.kernel.tools.research import page_read

    pages = {"https://a.example/post": "word " * 1803, "https://a.example/long": 'a "quoted" line\n' * 2500,
             "https://a.example/zh": "机器学习" * 6000}
    monkeypatch.setattr(R, "read_page", lambda url: (pages[url], "direct"))
    post = page_read(_ctx(), "https://a.example/post")
    assert post["text"] == pages["https://a.example/post"] and not post["clipped"]
    for url in ("https://a.example/long", "https://a.example/zh"):
        got, at = "", 0
        while at is not None:
            part = page_read(_ctx(), url, offset=at)
            assert len(json.dumps(part, indent=1)) <= K.MAX_OUTPUT  # shown whole
            got, at = got + part["text"], part.get("next_offset")
        assert got == pages[url]


def test_an_address_on_this_machine_is_read_by_webfetch_only_and_no_outside_reader_sees_it(monkeypatch):
    monkeypatch.setattr(R, "_jina", lambda *a, **k: pytest.fail("sent to an outside reader"))
    monkeypatch.setattr(R, "_get_local", lambda url: "ok")
    for url in ("http://localhost:8000/health", "http://127.0.0.1:8000/", "http://10.0.0.4/x", "http://[::1]/", "http://box/"):
        assert _general("webfetch").execute(_ctx(), url=url)["text"] == "ok"
        with pytest.raises(RuntimeError, match="on this machine"):
            R.read_page(url)
    assert not R._on_this_network("https://8.8.8.8/") and not R._on_this_network("https://openai.com/index")


PRIVATE = ["https://user:hunter2@files.example.com/a.pdf", "https://example.com/r?token=abc", "https://example.com/r?apiKey=abc1",
           "https://b.s3.amazonaws.com/a.pdf?X-Amz-Expires=60&X-Amz-Signature=0f", "https://x.blob.core.windows.net/a?sv=1&sig=ab%2Bc",
           "https://example.com/reset/9f8a7c6b5d4e3f2a1b0c", "https://hooks.slack.com/services/T0/B0/a1B2c3D4e5F6g7H8i9J0k1L2",
           "https://docs.google.com/document/d/1aBcD3fGhIjKlMnOpQrStUvWxYz0123456789/edit", "https://example.com/r?u=a%2526password%253Dhunter2",
           "https://example.com/s/123e4567-e89b-12d3-a456-426614174000", "https://example.com/dl;key=abc/file.pdf",
           "https://example.com/a?authkey=1", "https://example.com/a?ticket=abc123", "https://www.dropbox.com/s/abc123def456ghi/a.pdf",
           "https://example.com/v/aB3-dE6_gH9-jK2mN5pQ8r", "https://example.com/" + "eyJa." * 20_000]
OPEN = ["https://openreview.net/pdf?id=aBcD3fGhIj", "https://arxiv.org/pdf/2501.00001", "https://example.com/blog?page=2&lang=en",
        "https://proceedings.neurips.cc/paper_files/paper/2023/file/ac662d74829e4407ce1d126477f4a03a-Paper-Conference.pdf",
        "https://example.com/2026/12/how-we-trained-a-4b-model-on-one-gpu-in-3-hours", "https://example.com/keyboards/tokenizers.pdf",
        "https://openaccess.thecvf.com/content/CVPR2023/papers/Kirillov_Segment_Anything_CVPR_2023_paper.pdf",
        "https://storage.googleapis.com/deepmind-media/gemini/gemini_v2_5_report.pdf",
        "https://proceedings.iclr.cc/paper_files/paper/2024/file/ac662d74829e4407ce1d126477f4a03a-Paper-Conference.pdf",
        "https://cdn.openai.com/pdf/123e4567-e89b-12d3-a456-426614174000/model_card.pdf"]


def _refuses(sent, body=None):
    def get(url, timeout=20):
        sent.append(url)
        if url.startswith("https://r.jina.ai/"):
            return b"Title: a page\n\nIts text."
        if body is None:
            raise RuntimeError("HTTP 403")
        return body
    return get


@pytest.mark.parametrize("body", [None, b"%PDF-1.7", b"<html><body>Sign in</body></html>", b'{"a": 1}'])
def test_a_link_that_may_hold_a_key_goes_only_to_its_own_site(monkeypatch, body):
    """Three links holding a secret were passed whole to Jina Reader when their site refused."""
    monkeypatch.setattr(R, "_on_this_network", lambda url: False)
    for url in PRIVATE:
        sent = []
        try:
            _, via = R.read_page(url, get=_refuses(sent, body))
            assert via != "jina-reader"
        except RuntimeError as exc:
            assert "not sent to an outside reader" in str(exc)
        assert sent == [url]


def test_public_links_still_go_through_the_outside_reader_but_never_from_webfetch(monkeypatch):
    monkeypatch.setattr(R, "_on_this_network", lambda url: False)
    for url in OPEN:
        assert R.read_page(url, get=_refuses([])) == ("Title: a page\n\nIts text.", "jina-reader")
        for body in (None, b"%PDF-1.7", b"<html><body>Sign in</body></html>", b'{"a": 1}'):
            sent = []
            try:
                R.read_page(url, get=_refuses(sent, body), local=True)
            except RuntimeError as exc:
                assert "`research page`" in str(exc)
            assert not [u for u in sent if "jina" in u]


def test_a_private_address_is_known_by_where_it_leads_not_by_how_it_is_written(monkeypatch):
    """A name that resolves to a private address had its whole link, token and all, sent to Jina Reader."""
    names = {"wiki.corp.example.com": "10.1.2.3", "blog.example.com": "93.184.215.14", "vpn.example.com": "198.18.0.9"}
    v6 = {"vpn.example.com": "fdfe:dcba:9876::5", "home.example.com": "fdfe:dcba:9876::6"}

    def resolve(host, port, *a, **kw):
        found = [names.get(host) or {"127.1": "127.0.0.1", "0x7f.0.0.1": "127.0.0.1"}.get(host), v6.get(host)]
        return [(2, 1, 6, "", (a, 0)) for a in found if a]

    monkeypatch.setattr(R.socket, "getaddrinfo", resolve)
    sent = []
    for host in ("127.1", "0x7f.0.0.1", "localhost.", "wiki.corp.example.com"):
        with pytest.raises(RuntimeError, match="not a public page"):
            R.read_page(f"http://{host}/x?token=abc", get=lambda url, timeout=20: sent.append(url) or b"")
    assert not sent
    assert not R._on_this_network("https://blog.example.com/") and not R._on_this_network("https://vpn.example.com/")
    assert R._on_this_network("https://home.example.com/")


def test_a_public_page_cannot_send_the_reader_to_this_machine():
    req = R.urllib.request.Request("https://blog.example.com/")
    with pytest.raises(RuntimeError, match="private address"):
        R._PublicRedirects().redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:7477/api")


def test_a_public_page_over_plain_http_is_read(monkeypatch):
    import http.server
    import threading

    class Page(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"plain")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert R._get(f"http://127.0.0.1:{srv.server_port}/") == b"plain"
    finally:
        srv.shutdown()


def test_two_threads_of_one_site_are_two_links():
    """The query names the page on many sites: four Hacker News threads were merged into one lead, and opening one
    counted as opening the others."""
    from opentrain.kernel.tools.recipe_design import was_opened

    hn = [f"https://news.ycombinator.com/item?id={i}" for i in (111, 222, 333)]
    kept, more, repeats = R._practice({("web", 0): [{"source": "web", "title": u, "url": u} for u in hn]}, ["web"], 1)
    assert len(kept) == 1 and len(more["web"]) == 2 and repeats == 0
    assert was_opened(hn[0] + "&utm_source=x", {R.link_key(hn[0])}) and not was_opened(hn[1], {R.link_key(hn[0])})
    post = "https://www.reddit.com/r/LocalLLaMA/comments/1abc2/a_title/"
    assert was_opened("https://old.reddit.com/r/LocalLLaMA/comments/1abc2", {R.link_key(post)})
    assert not was_opened("https://www.reddit.com/r/LocalLLaMA/", {R.link_key(post)})
    paper = R.links_in({}, {"paper": "openreview:695uEGvktv"})
    assert was_opened("https://openreview.net/forum?id=695uEGvktv&noteId=x", paper)
    assert was_opened("https://openreview.net/pdf?id=695uEGvktv", paper) and not was_opened("https://openreview.net/forum?id=B", paper)
    assert R.link_key("https://twitter.com/a/status/12") == R.link_key("https://x.com/a/status/12?s=20")
    assert was_opened("https://github.com/o/r?tab=readme-ov-file", {R.link_key("https://github.com/o/r/blob/main/a.md")})


def test_a_bot_check_is_not_an_opened_page(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from opentrain.kernel.project import Project
    from opentrain.kernel.tools import research as T

    project = Project(tmp_path)
    sid = project.store.create("session", {"title": "r"})["id"]
    ctx = SimpleNamespace(project=project, session_id=sid, agent=SimpleNamespace(name="explore"))
    monkeypatch.setattr(R, "read_page", lambda url, **kw: ("Just a moment", "bot-check") if "wall" in url
                        else ("The post. " * 40, "direct"))
    T.page_read(ctx, "https://wall.example/a")
    T.page_read(ctx, "https://blog.example/b")
    assert T.seen_by(ctx)["opened"] == ["blog.example/b"]
