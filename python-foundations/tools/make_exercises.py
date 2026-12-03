"""Generate exNN.py (stubs) from solNN.py (maintainer tool).

Every function/method body is replaced by its docstring, any `# Hint:` comments,
and `raise NotImplementedError`. Put "PROVIDED" in a function or class docstring to keep it as is.
Usage: python tools/make_exercises.py            # all days
"""
import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]


def stub(src: str) -> str:
    lines = src.splitlines()
    tree = ast.parse(src)
    edits = []  # (first_body_line_idx, last_line_idx, indent, hints)
    provided = set()
    for node in ast.walk(tree):  # methods of a PROVIDED class are kept too
        if isinstance(node, ast.ClassDef) and "PROVIDED" in (ast.get_docstring(node) or ""):
            provided |= {id(n) for n in node.body}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or id(node) in provided:
            continue
        doc = ast.get_docstring(node)
        if doc and "PROVIDED" in doc:
            continue
        body = node.body
        start = body[1].lineno - 1 if doc and len(body) > 1 else (None if doc else body[0].lineno - 1)
        if start is None:
            continue
        end = node.end_lineno  # exclusive index
        indent = re.match(r"\s*", lines[body[-1].lineno - 1]).group(0)
        hints = [l for l in lines[start:end] if l.strip().startswith("# Hint")]
        edits.append((start, end, indent, hints))
    # apply bottom-up; skip edits nested inside an outer edited function
    edits.sort(reverse=True)
    applied = []
    for s, e, ind, hints in edits:
        if any(s >= a and e <= b for a, b in applied):
            continue
        lines[s:e] = [h if h.startswith(ind) else ind + h.strip() for h in hints] + [
            f'{ind}raise NotImplementedError("TODO: your code here")'
        ]
        applied.append((s, e))
    out = "\n".join(lines) + "\n"
    return out.replace('"""Solutions', '"""Exercises', 1)


if __name__ == "__main__":
    for sol in sorted(ROOT.glob("day*/sol*.py")):
        ex = sol.with_name("ex" + sol.name[3:])
        ex.write_text(stub(sol.read_text()))
        print("wrote", ex.relative_to(ROOT))
