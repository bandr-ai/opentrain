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
    assert r["practice_dropped"]["same_thread"] == 12  # and the web page both queries returned
    assert r["providers"]["hn"] == {"status": "ok", "returned": 12, "kept": 1}
    assert r["providers"]["github"]["status"] == "ok" and r["providers"]["github"]["kept"] == 1
    assert "thread" not in hns[0]


def test_leads_past_the_limit_are_counted_by_source():
    rows = lambda s: lambda q, n: [{"title": f"{s} {q} {i}", "url": f"https://{s}.example/{q}/{i}"} for i in range(5)]  # noqa: E731
    r = R.search(["a", "b"], sources=["github", "web"], fetch={"github": rows("github"), "web": rows("web")}, limit=6)
    assert [x["source"] for x in r["practice"]] == ["github", "web"] * 3
    assert r["practice_dropped"]["over_limit"] == {"github": 7, "web": 7}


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
    searx = lambda url: {"results": [{"title": "T", "url": "https://t.example/", "content": ""}]}  # noqa: E731
    rows = R._open_web("grpo", 5, get=lambda url: _fix("ddg_anomaly.html").encode(), searx=searx,
                       base="http://127.0.0.1:8899")
    assert [r["url"] for r in rows] == ["https://t.example/"] and "anomaly page" in rows.notes[0]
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
    assert via == "direct" and text.startswith("[Read directly: the page looked like a bot check (the site showed "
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

    monkeypatch.setattr(R.urllib.request, "urlopen", lambda req, timeout: seen.append(req.full_url) or Answer())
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
    assert len(one[1]) == 1  # a task named is the only one asked


def test_missing_lineage_is_unknown_and_listed_after_the_originals(tmp_path, monkeypatch):
    assert models.lineage("someone/coder-7b", []) == {"kind": "unknown"}
    assert models.lineage("Qwen/Qwen3.5-9B", ["base_model:finetune:Qwen/Qwen3.5-9B-Base"]) == {"kind": "original"}
    # an untagged repo is a lab's own release only when the Hub shows that org releasing its own models
    assert models.lineage("Qwen/Qwen3.5-9B-Base", []) == {"kind": "unknown"}
    assert models.lineage("Qwen/Qwen3.5-9B-Base", [], {"qwen"}) == {"kind": "original"}
    assert models.labs([{"id": "Qwen/Qwen3.5-9B", "tags": ["base_model:finetune:Qwen/Qwen3.5-9B-Base"]},
                        {"id": "x/Qwen3.5-9B-tuned", "tags": ["base_model:finetune:Qwen/Qwen3.5-9B"]},
                        {"id": "Qwen/Qwen3.5-9B-Base", "tags": []}]) == {"qwen"}
    # #171 review: a quantizer's re-upload, a repo others quantize and an org's fine-tune of its own mirror are no
    # lab's releases; being named as a base alone makes nothing original
    rows = [{"id": "unsloth/gemma-2b-it", "tags": []},
            {"id": "unsloth/gemma-2b-it-bnb-4bit", "tags": ["base_model:quantized:unsloth/gemma-2b-it"]},
            {"id": "Orenguteng/Lexi-8B", "tags": []},
            {"id": "bartowski/Lexi-8B-GGUF", "tags": ["base_model:quantized:Orenguteng/Lexi-8B"]},
            {"id": "NousResearch/Meta-Llama-3-8B", "tags": []},
            {"id": "NousResearch/Hermes-2-Pro-Llama-3-8B", "tags": ["base_model:finetune:NousResearch/Meta-Llama-3-8B"]},
            {"id": "y/Qwen3.5-9B-Base-CPT", "tags": ["base_model:finetune:Qwen/Qwen3.5-9B-Base"]}]
    released = models.labs(rows)
    assert released == set()
    kinds = {r["id"]: models.lineage(r["id"], r["tags"], released)["kind"] for r in rows}
    assert kinds == {"unsloth/gemma-2b-it": "unknown", "unsloth/gemma-2b-it-bnb-4bit": "quantized",
                     "Orenguteng/Lexi-8B": "unknown", "bartowski/Lexi-8B-GGUF": "quantized",
                     "NousResearch/Meta-Llama-3-8B": "unknown", "NousResearch/Hermes-2-Pro-Llama-3-8B": "finetune",
                     "y/Qwen3.5-9B-Base-CPT": "finetune"}
    assert models.lineage("Qwen/Qwen3.5-9B-Base", [], released) == {"kind": "unknown"}
    assert models.lineage("meta-llama/Llama-3.1-8B-Instruct", ["base_model:finetune:meta-llama/Llama-3.1-8B"]) == {
        "kind": "original"}
    for name in ("x/Qwen3.5-9B-GGUF", "x/Qwen3.5-9B-AWQ", "x/m-GPTQ-Int4", "x/m-NVFP4", "x/m-exl2-4.0bpw", "x/m-Q4_K_M"):
        assert models.lineage(name, [])["kind"] == "quantized", name
    assert models.lineage("x/plain-model", ["gguf"])["kind"] == "quantized"  # the library tag alone
    assert models.lineage("x/model-gguf-free", [])["kind"] == "quantized"

    only_unknown = [{"id": "someone/coder-7b", "tags": [], "downloads": 5},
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
