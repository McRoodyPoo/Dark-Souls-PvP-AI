"""rules.txt: the bot's knobs in one plain text file, editable while it runs.

Every number / switch the rules hang on (ranges, timings, chances, on/off switches) is listed
in rules.txt as `NAME = value`, grouped under the comment that explains it in the code. Edit
a value and save: the running bot applies it within about a second (it prints what changed).
Delete a line, or put # in front of it, and that knob goes back to the code's value.
A line that doesn't parse is skipped with a message; the old value stays.

The file wins over the code: at startup the bot prints every knob where the two differ.

    python -m ptde_ai.rulefile            # write rules.txt (or add new knobs, keeping your values)
"""
from __future__ import annotations

import ast
import importlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RULES_PATH = ROOT / "rules.txt"
PKG = Path(__file__).resolve().parent

# modules whose knobs go in the file (the fight brain first, then the arena / summon helpers)
MODULES = ["brain", "walls", "homing", "outcomes", "kicktune", "adapt", "escape", "redsign",
           "greet", "heal", "roundend", "dragonblood", "dismiss", "itemack", "humanity"]
SWITCHES = "switches"          # [switches] = brain.Config fields, applied to the running brain.cfg
SKIP = {"FISTS", "L2"}          # ids and pad constants, not knobs
CONST = re.compile(r"^[A-Z][A-Z0-9_]*$")
SECTION = re.compile(r"^\[(\w+)\]")
LINE = re.compile(r"^([A-Za-z_]\w*)\s*=\s*(.+)$")


def _plain(v) -> bool:
    """A value that's easy to edit by hand: a number, bool, string, or a tuple/dict of those."""
    if isinstance(v, (bool, int, float, str)):
        return True
    if isinstance(v, tuple):
        return all(_plain(x) for x in v)
    if isinstance(v, dict):
        return all(isinstance(k, (int, str)) and _plain(x) for k, x in v.items())
    return False


def _literal(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        # math.pi / 2 and the like: evaluate simple math, nothing else
        try:
            src = ast.unparse(node)
            if re.fullmatch(r"[\d\s.+\-*/()]*(math\.pi[\d\s.+\-*/()]*)*", src):
                import math
                return eval(src, {"math": math, "__builtins__": {}})
        except Exception:
            pass
    raise ValueError


def _function_only_uses(tree: ast.Module) -> tuple[set, set]:
    """Names read inside function bodies, and names read anywhere else (import-time copies)."""
    inside, outside = set(), set()

    def visit(node, in_fn):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for d in node.args.defaults + node.args.kw_defaults:
                if d is not None:
                    visit(d, in_fn)
            for d in getattr(node, "decorator_list", []):
                visit(d, in_fn)
            for b in (node.body if isinstance(node.body, list) else [node.body]):
                visit(b, True)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            (inside if in_fn else outside).add(node.id)
        for c in ast.iter_child_nodes(node):
            visit(c, in_fn)

    visit(tree, False)
    return inside, outside


def scan(mod: str) -> list[dict]:
    """The knobs in ptde_ai/<mod>.py: top-level `NAME = literal` lines, with their comments."""
    path = PKG / f"{mod}.py"
    src = path.read_text()
    lines = src.splitlines()
    tree = ast.parse(src)
    _, outside = _function_only_uses(tree)
    knobs = []
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and CONST.match(node.targets[0].id)):
            continue
        name = node.targets[0].id
        if name in SKIP:
            continue
        try:
            value = _literal(node.value)
        except ValueError:
            continue
        if not _plain(value) or isinstance(value, str):
            continue
        first = lines[node.lineno - 1]
        inline = first.split("#", 1)[1].strip() if "#" in first and node.lineno == node.end_lineno else ""
        block, i = [], node.lineno - 2          # the comment block right above it
        while i >= 0 and lines[i].lstrip().startswith("#"):
            block.insert(0, lines[i].lstrip()[1:].strip())
            i -= 1
        knobs.append({"name": name, "value": value, "inline": inline, "block": block,
                      "live": name not in outside})
    return knobs


def scan_switches() -> list[dict]:
    tree = ast.parse((PKG / "brain.py").read_text())
    lines = (PKG / "brain.py").read_text().splitlines()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Config":
            out = []
            for st in node.body:
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value:
                    try:
                        v = ast.literal_eval(st.value)
                    except Exception:
                        continue
                    first = lines[st.lineno - 1]
                    inline = first.split("#", 1)[1].strip() if "#" in first else ""
                    block, i = [], st.lineno - 2
                    while i >= 0 and lines[i].lstrip().startswith("#"):
                        block.insert(0, lines[i].lstrip()[1:].strip())
                        i -= 1
                    out.append({"name": st.target.id, "value": v, "inline": inline,
                                "block": block, "live": True})
            return out
    return []


def _aliases() -> dict[tuple[str, str], list[tuple[str, str]]]:
    """(module, NAME) -> [(other module, its name for it)] for every `from .module import NAME`
    in ptde_ai, and `from ptde_ai.module import NAME` in scripts/run_bot.py (= __main__)."""
    out: dict[tuple[str, str], list[tuple[str, str]]] = {}
    files = [(f, f"ptde_ai.{f.stem}") for f in PKG.glob("*.py")]
    files.append((ROOT / "scripts" / "run_bot.py", "__main__"))
    for f, modname in files:
        if not f.exists():
            continue
        for node in ast.walk(ast.parse(f.read_text())):
            if not (isinstance(node, ast.ImportFrom) and node.module):
                continue
            if node.level == 1:
                src = node.module
            elif node.level == 0 and node.module.startswith("ptde_ai."):
                src = node.module.split(".", 1)[1]
            else:
                continue
            for a in node.names:
                if CONST.match(a.name):
                    out.setdefault((src, a.name), []).append((modname, a.asname or a.name))
    return out


def _fmt(v) -> str:
    return repr(v)


def _wrap(text: str, width: int = 98) -> list[str]:
    words, out, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    return out + ([cur] if cur else [])


HEADER = """\
# rules.txt - the bot's knobs. Edit a value and save: the running bot picks it up within ~1 s
# and prints what changed. Delete a line (or put # in front) to go back to the code's value.
#
#   NAME = value          numbers, True/False, (a, b) tuples, {"key": value} dicts
#   [section]             which part of the bot the knobs below belong to
#   (restart)             marked knobs are copied when the bot starts: they only change on a restart
#
# Units are in the names: _M metres, _MS milliseconds, _S seconds, _MPS metres/second,
# _DEG degrees, _RAD radians, _FRAC a share (0-1). The full rules, in words: RULES.md.
# This file wins over the code (the bot lists the differences when it starts).
# Regenerate / add new knobs, keeping your values:  .venv/bin/python -m ptde_ai.rulefile
"""


def render(keep: dict[tuple[str, str], str] | None = None) -> str:
    keep = keep or {}
    out = [HEADER]
    sections = [(SWITCHES, scan_switches())] + [(m, scan(m)) for m in MODULES]
    for sec, knobs in sections:
        if not knobs:
            continue
        title = "on/off switches and settings (brain.Config)" if sec == SWITCHES else f"ptde_ai/{sec}.py"
        out.append(f"\n[{sec}]   # {title}\n")
        last_block = None
        for k in knobs:
            if k["block"] and k["block"] != last_block:
                text = " ".join(b for b in k["block"] if b)
                body = _wrap(text)
                if len(body) > 4:
                    body = body[:4]
                    body[-1] += " ..."
                out.append("")
                out.extend(f"## {b}" for b in body)
                last_block = k["block"]
            val = keep.get((sec, k["name"]), _fmt(k["value"]))
            note = k["inline"]
            if not k["live"]:
                note = f"(restart) {note}".strip()
            line = f"{k['name']} = {val}"
            out.append(f"{line:<40} # {note}" if note else line)
    return "\n".join(out) + "\n"


def parse(text: str) -> tuple[dict[tuple[str, str], str], list[str]]:
    """{(section, NAME): value source} and the problems found."""
    vals, errs, sec = {}, [], None
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = SECTION.match(line)
        if m:
            sec = m.group(1)
            continue
        m = LINE.match(line)
        if not m or sec is None:
            errs.append(f"line {n}: can't read {raw.strip()!r}")
            continue
        val = m.group(2)
        # an inline comment: a # outside quotes
        val = re.split(r"\s+#", val, maxsplit=1)[0].strip()
        vals[(sec, m.group(1))] = val
    return vals, errs


def _coerce(new, old):
    """new (parsed) in the type of old, or raise ValueError."""
    if isinstance(old, str):
        if isinstance(new, str):
            return new
    elif isinstance(old, bool):
        if isinstance(new, bool):
            return new
    elif isinstance(old, float):
        if isinstance(new, (int, float)) and not isinstance(new, bool):
            return float(new)
    elif isinstance(old, int):
        if isinstance(new, int) and not isinstance(new, bool):
            return new
        if isinstance(new, float) and new.is_integer():
            return int(new)
    elif isinstance(old, tuple):
        if isinstance(new, (tuple, list)) and len(new) == len(old):
            return tuple(_coerce(a, b) for a, b in zip(new, old))
    elif isinstance(old, dict):
        if isinstance(new, dict):
            return {k: (_coerce(v, old[k]) if k in old else v) for k, v in new.items()}
    raise ValueError(f"expected {type(old).__name__} like {old!r}")


class RuleFile:
    """Watches rules.txt and applies it to the running modules and brain.cfg."""

    def __init__(self, cfg, path: Path = RULES_PATH):
        self.cfg, self.path = cfg, path
        self.mtime = None
        self.orig: dict[tuple[str, str], object] = {}     # code values, for reverting
        self.applied: dict[tuple[str, str], object] = {}
        self.restart_only = {(m, k["name"]) for m in MODULES for k in scan(m) if not k["live"]}
        self.aliases = _aliases()
        self.started = False

    def _get(self, sec, name):
        if sec == SWITCHES:
            return getattr(self.cfg, name)
        return getattr(importlib.import_module(f"ptde_ai.{sec}"), name)

    def _set(self, sec, name, v):
        if sec == SWITCHES:
            setattr(self.cfg, name, v)
            return
        setattr(importlib.import_module(f"ptde_ai.{sec}"), name, v)
        for modname, local in self.aliases.get((sec, name), []):
            mod = sys.modules.get(modname)
            if mod is not None and hasattr(mod, local):
                setattr(mod, local, v)

    def poll(self) -> list[str]:
        """Re-read the file if it changed; returns lines to print."""
        try:
            m = self.path.stat().st_mtime
        except OSError:
            if self.applied:
                return self._apply({}, [f"rules.txt is gone: all knobs back to the code's values"])
            return []
        if m == self.mtime:
            return []
        self.mtime = m
        try:
            vals, errs = parse(self.path.read_text())
        except OSError as e:
            return [f"rules.txt: can't read it ({e})"]
        return self._apply(vals, [f"rules.txt: {e}" for e in errs])

    def _apply(self, vals, msgs) -> list[str]:
        first = not self.started
        self.started = True
        want = {}
        for (sec, name), src in vals.items():
            if sec != SWITCHES and sec not in MODULES:
                msgs.append(f"rules.txt: unknown section [{sec}] ({name} skipped)")
                continue
            try:
                cur = self._get(sec, name)
            except (AttributeError, ImportError):
                msgs.append(f"rules.txt: [{sec}] has no {name} (skipped)")
                continue
            key = (sec, name)
            if key not in self.orig:
                self.orig[key] = cur
            try:
                want[key] = _coerce(_literal(ast.parse(src, mode="eval").body), self.orig[key])
            except (ValueError, SyntaxError) as e:
                msgs.append(f"rules.txt: {name} = {src} not used ({e}); keeping {cur!r}")
                if key in self.applied:
                    want[key] = self.applied[key]
        # knobs that left the file go back to the code's value
        for key in list(self.applied):
            if key not in want:
                want[key] = self.orig[key]
        for key, v in want.items():
            cur = self._get(*key)
            if cur == v:
                if key in self.applied or v != self.orig[key]:
                    self.applied[key] = v
                continue
            self._set(*key, v)
            self.applied[key] = v
            if v == self.orig[key] and not first:
                self.applied.pop(key, None)
            tag = " (needs a restart to take effect)" if key in self.restart_only and not first else ""
            word = "rules.txt overrides" if first else "rules.txt:"
            msgs.append(f"{word} {key[1]} = {v!r} (was {cur!r}){tag}")
        return msgs


def main():
    keep = {}
    if RULES_PATH.exists():
        keep, _ = parse(RULES_PATH.read_text())
    RULES_PATH.write_text(render(keep))
    n = sum(1 for ln in RULES_PATH.read_text().splitlines() if LINE.match(ln))
    print(f"wrote {RULES_PATH} ({n} knobs{', your values kept' if keep else ''})")


if __name__ == "__main__":
    main()
