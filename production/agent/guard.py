"""Check that figures quoted by the LLM appear in the tool results."""
import json
import re

_FIGURE = re.compile(r"(?<![\w.])(\d+\.\d+(?:[eE]-?\d+)?|\d+(?=\s*[%٪]))(\s*[%٪])?")
_ANY = re.compile(r"\d+(?:\.\d+)?(?:[eE]-?\d+)?")


def unverified_figures(answer, tool_outputs, question=""):
    """Decimals / percentages in `answer` with no source (best effort)."""
    seen = {float(m) for m in _ANY.findall(
        json.dumps(tool_outputs, ensure_ascii=False, default=str)
        + " " + question)}
    text = answer.replace("٫", ".")
    bad = []
    for number, percent in _FIGURE.findall(text):
        value = float(number)
        decimals = len(number.split(".")[1].split("e")[0].split("E")[0]) if "." in number else 0
        tol = 0.5 * 10 ** -decimals + 1e-12
        options = [value] + ([value / 100] if percent else [])
        tols = [tol] + ([tol / 100] if percent else [])
        if not any(abs(s - o) <= (t if "e" not in number.lower() else abs(o) * 0.01)
                   for o, t in zip(options, tols) for s in seen):
            bad.append(number + percent.strip())
    return bad
