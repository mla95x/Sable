"""Static check that a change touches comments and docstrings only.

For every file that differs between BASE (default origin/release-merge) and the working tree:
  .py                          both versions parsed with ast, docstrings removed (the first statement of a module,
                               class or function when it is a string constant), ast.dump compared
  .cu .cuh .c .cpp .h          // and /* */ comments removed (outside string and character literals), then all
                               whitespace removed, compared
  .sh                          # comments removed (outside quotes; # starts a comment only at a word start),
                               trailing whitespace and empty lines dropped, compared
  .md                          documentation: allowed
Any other changed file, and any added or deleted file other than this script, fails the check.

  python tools/check_comment_only.py [BASE] [--skip-changed-since REV]
  python tools/check_comment_only.py --strings-and-paths BASE

--skip-changed-since REV  leaves out the files that differ between REV and the working tree (a later change of
                          another kind, checked by its own mode).
--strings-and-paths BASE  a change of string literals and hard-coded paths: a .py file passes when its ast.dump,
                          docstrings removed and every str constant replaced by one placeholder, equals BASE's; in
                          addition only the path defaults of PATH_ALLOW (an environment variable read with the old
                          path's neutral default, and the `import os` it needs) may differ.  Other file types as above.

Exit status 0 when every changed file passes."""
import ast
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SELF = os.path.relpath(os.path.abspath(__file__), ROOT)
C_EXT = (".cu", ".cuh", ".c", ".cpp", ".h")


def git(*args):
    return subprocess.run(["git", "-C", ROOT] + list(args), check=True, capture_output=True).stdout


def changed(base):
    """[(status, path)] of the working tree against base, untracked files included."""
    out = []
    for line in git("diff", "--name-status", "--no-renames", base).decode().splitlines():
        st, path = line.split("\t", 1)
        out.append((st[0], path))
    for path in git("ls-files", "--others", "--exclude-standard").decode().splitlines():
        out.append(("A", path))
    return out


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
                    and isinstance(b[0].value.value, str):
                node.body = b[1:]
    return tree


def py_key(src):
    return ast.dump(strip_docstrings(ast.parse(src)))


# (path, line in the new file): ("assign", NAME, ENV) for NAME = os.environ.get("ENV", "<default>") replacing a
# hard-coded path constant, or ("import", "os") for the module-level `import os` that read needs
PATH_ALLOW = {
    ("zk/glm_ref.py", 23): ("assign", "CKPT", "SABLE_GLM_REF_MODEL"),
    ("scripts/layer1_big.py", 11): ("import", "os"),
    ("scripts/layer1_big.py", 22): ("assign", "MODEL", "SABLE_FO_MODEL"),
    ("scripts/layer1_big_glm.py", 7): ("import", "os"),
    ("scripts/layer1_big_glm.py", 18): ("assign", "MODEL", "SABLE_FO_MODEL"),
}
PLACEHOLDER = "<str>"


def _env_get(v, env):
    """v is os.environ.get("env", "<str constant>")."""
    return isinstance(v, ast.Call) and not v.keywords and len(v.args) == 2 \
        and isinstance(v.func, ast.Attribute) and v.func.attr == "get" \
        and isinstance(v.func.value, ast.Attribute) and v.func.value.attr == "environ" \
        and isinstance(v.func.value.value, ast.Name) and v.func.value.value.id == "os" \
        and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in v.args) and v.args[0].value == env


def apply_path_allow(tree, path):
    """Undo the PATH_ALLOW changes of path in the new tree; returns the entries that did not match."""
    todo = {ln: e for (p, ln), e in PATH_ALLOW.items() if p == path}
    body = []
    for st in tree.body:
        e = todo.get(st.lineno)
        if e and e[0] == "import" and isinstance(st, ast.Import) and len(st.names) == 1 \
                and st.names[0].name == e[1] and st.names[0].asname is None:
            del todo[st.lineno]
            continue
        if e and e[0] == "assign" and isinstance(st, ast.Assign) and len(st.targets) == 1 \
                and isinstance(st.targets[0], ast.Name) and st.targets[0].id == e[1] and _env_get(st.value, e[2]):
            st.value = ast.Constant(PLACEHOLDER)
            del todo[st.lineno]
        body.append(st)
    tree.body = body
    return [f"{path}:{ln} {e}" for ln, e in sorted(todo.items())]


def py_key_strings(src, path=None):
    """ast.dump without docstrings, every str constant replaced by PLACEHOLDER; with path, PATH_ALLOW undone."""
    tree = strip_docstrings(ast.parse(src))
    missed = apply_path_allow(tree, path) if path else []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = PLACEHOLDER
    return ast.dump(tree), missed


def c_strip(src):
    """src without // and /* */ comments (string and character literals kept) and without whitespace."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1])
            i = j + 1
        elif src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            if j < 0:
                raise ValueError("unterminated /* comment")
            out.append(" ")
            i = j + 2
        else:
            out.append(c)
            i += 1
    return "".join(ch for ch in "".join(out) if not ch.isspace())


def sh_strip(src):
    """src without # comments (outside quotes, at a word start); trailing whitespace and empty lines dropped."""
    lines = []
    for line in src.split("\n"):
        out, q, i = [], None, 0
        while i < len(line):
            c = line[i]
            if q:
                out.append(c)
                if c == "\\" and q == '"' and i + 1 < len(line):
                    out.append(line[i + 1])
                    i += 1
                elif c == q:
                    q = None
            elif c == "\\" and i + 1 < len(line):
                out.append(line[i:i + 2])
                i += 1
            elif c in "\"'":
                q = c
                out.append(c)
            elif c == "#" and (i == 0 or line[i - 1].isspace() or line[i - 1] in ";|&("):
                break
            else:
                out.append(c)
            i += 1
        s = "".join(out).rstrip()
        if s:
            lines.append(s)
    return "\n".join(lines)


def check(base, strings=False, skip_since=None):
    ok, counts = True, {}
    skip = {p for _, p in changed(skip_since)} if skip_since else set()
    for st, path in changed(base):
        ext = os.path.splitext(path)[1]
        if path == SELF:
            print(f"skip   {path} (this script)")
            continue
        if path in skip:
            print(f"skip   {path} (changed since {skip_since})")
            continue
        if st != "M":
            if ext == ".md":
                print(f"doc    {path} ({st})")
                counts["md"] = counts.get("md", 0) + 1
                continue
            print(f"FAIL   {path}: status {st} (only modified files may change)")
            ok = False
            continue
        old = git("show", f"{base}:{path}").decode()
        new = open(os.path.join(ROOT, path)).read()
        if ext == ".py" and strings:
            ko, _ = py_key_strings(old)
            kn, missed = py_key_strings(new, path)
            same = ko == kn and not missed
            for m in missed:
                print(f"FAIL   {path}: allowlisted path change not found: {m}")
        elif ext == ".py":
            same = py_key(old) == py_key(new)
        elif ext in C_EXT:
            same = c_strip(old) == c_strip(new)
        elif ext == ".sh":
            same = sh_strip(old) == sh_strip(new)
        elif ext == ".md":
            same = True
        else:
            print(f"FAIL   {path}: file type {ext or '(none)'} not allowed")
            ok = False
            continue
        counts[ext] = counts.get(ext, 0) + 1
        print(("ok     " if same else "FAIL   ") + path)
        ok &= same
    print("files by type:", counts)
    what = "string-literal and allowlisted path-default" if strings else "comment/docstring-only"
    print(f"PASS: {what} change" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    strings = skip_since = None
    if "--strings-and-paths" in a:
        i = a.index("--strings-and-paths")
        strings = True
        base = a[i + 1]
        del a[i:i + 2]
    if "--skip-changed-since" in a:
        i = a.index("--skip-changed-since")
        skip_since = a[i + 1]
        del a[i:i + 2]
    if not strings:
        base = a.pop(0) if a else "origin/release-merge"
    if a:
        sys.exit(f"unexpected arguments: {a}")
    sys.exit(0 if check(base, bool(strings), skip_since) else 1)
