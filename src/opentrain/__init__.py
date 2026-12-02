"""OpenTrain: the open harness for training models."""

__version__ = "0.2.0"


def _name_our_requests() -> None:
    """Every HTTP call OpenTrain makes with urllib says it is OpenTrain. Python's default agent
    (``Python-urllib/3.x``) is refused outright by some edges in front of model servers (Cloudflare
    error 1010), which reads as a model that cannot be reached."""
    import urllib.request

    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", f"opentrain/{__version__} (+https://github.com/bandr-ai/opentrain)")]
    urllib.request.install_opener(opener)


_name_our_requests()
