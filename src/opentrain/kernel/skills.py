"""Recipes as skills: folders holding a SKILL.md (name, description, the playbook).

Searched in order, later wins on a name clash: the bundled recipes, ``~/.config/opentrain/skills``,
``<project>/.opentrain/skills``. Skill names are ``family/verb`` (``goal/coding``, ``data/find``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from opentrain.kernel.agent import parse_markdown
from opentrain.kernel.tool import ToolError


def bundled_dir() -> Path:
    here = Path(__file__).resolve().parent.parent
    for cand in (here / "skills", here.parents[1] / "skills"):  # installed wheel, then a source checkout
        if cand.is_dir():
            return cand
    return here / "skills"


@dataclass
class Skill:
    name: str
    description: str
    body: str
    path: str
    source: str
    tools: tuple[str, ...] = ()
    """Tool packs this skill brings (``tools: coding, train`` in its front matter): loading it makes them visible."""

    def public(self) -> dict:
        return {"name": self.name, "description": self.description, "path": self.path, "source": self.source}


def _packs(value: object) -> tuple[str, ...]:
    """``tools: coding, train`` or ``tools: [coding, train]`` (or a block list)."""
    if isinstance(value, str):
        value = value.strip("[]").split(",")
    return tuple(str(p).strip() for p in value or () if str(p).strip())


class Skills:
    def __init__(self, directory: Path | None = None):
        from opentrain.kernel import config

        self.dirs = [(bundled_dir(), "bundled"), (config.global_dir() / "skills", "global")]
        if directory:
            self.dirs.append((directory / ".opentrain" / "skills", "project"))
        extra = config.load(directory).get("skills") if directory else None
        for d in extra or []:
            self.dirs.append((Path(d).expanduser(), "config"))

    def all(self) -> dict[str, Skill]:
        return self._load()[0]

    def broken(self) -> dict[str, str]:
        """Skill files that could not be read: path -> why. Shown, never skipped in silence."""
        return self._load()[1]

    def _load(self) -> tuple[dict[str, Skill], dict[str, str]]:
        out: dict[str, Skill] = {}
        bad: dict[str, str] = {}
        for d, source in self.dirs:
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*/SKILL.md")) + sorted(d.glob("*/*/SKILL.md")):
                try:
                    meta, body = parse_markdown(f.read_text(), str(f))
                except Exception as exc:  # noqa: BLE001 - one broken skill must not hide the others
                    bad[str(f)] = str(exc)
                    continue
                name = str(meta.get("name") or f.parent.name.replace("-", "/", 1))
                if not meta.get("description"):
                    bad[str(f)] = "no description in its front matter (the model picks skills by it)"
                out[name] = Skill(name, str(meta.get("description") or ""), body, str(f), source,
                                  _packs(meta.get("tools")))
        return out, bad

    def get(self, name: str) -> Skill:
        """By name (``train/post-train``) or by its folder (``post-train``), as the Agent Skills format names it."""
        sk = self.all()
        want = name.strip()
        if want in sk:
            return sk[want]
        for s in sk.values():
            if want in (Path(s.path).parent.name, s.name.replace("/", "-")):
                return s
        raise ToolError(f"no skill {name!r}; available: {', '.join(sorted(sk)) or 'none'}")

    def index(self) -> str:
        sk, bad = self._load()
        lines = [f"- {s.name}: {s.description}" for s in sorted(sk.values(), key=lambda s: s.name)]
        lines += [f"- (unreadable skill {path}: {why})" for path, why in bad.items()]
        return "\n".join(lines)
