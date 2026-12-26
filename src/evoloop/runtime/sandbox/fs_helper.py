"""Filesystem helper executed *inside* the sandbox as ``python -I -c FS_HELPER <op>``.

Running inside the container means symlinks are resolved where they actually point, so a symlink planted in the
workspace cannot be used to read or write outside it. ``-I`` (isolated mode) keeps the workspace off sys.path, so
agent-written modules (e.g. a malicious ``json.py``) cannot hijack the helper's imports.

Protocol: JSON request on stdin, JSON response on stdout: {"ok": true, ...} or {"ok": false, "kind", "error"}.
"""

from __future__ import annotations

FS_HELPER = r"""
import json, os, sys
ROOT = "/workspace"
FORBIDDEN_TOP = {".git"}

def fail(kind, msg):
    sys.stdout.write(json.dumps({"ok": False, "kind": kind, "error": msg})); sys.exit(0)

def resolve(rel, for_write=False):
    if not isinstance(rel, str) or rel == "" or "\x00" in rel:
        fail("path", "invalid path")
    if rel.startswith("/"):
        fail("path", "absolute paths are not allowed")
    full = os.path.realpath(os.path.join(ROOT, rel))
    if full != ROOT and not full.startswith(ROOT + "/"):
        fail("path", "path escapes the workspace")
    relp = os.path.relpath(full, ROOT)
    if for_write and relp.split("/")[0] in FORBIDDEN_TOP:
        fail("path", "writing inside .git is not allowed")
    return full, ("." if relp == "." else relp)

req = json.loads(sys.stdin.read() or "{}")
op = sys.argv[1]
if op == "resolve":
    full, relp = resolve(req["path"])
    sys.stdout.write(json.dumps({"ok": True, "path": relp, "exists": os.path.exists(full)}))
elif op == "read":
    full, relp = resolve(req["path"])
    if not os.path.isfile(full):
        fail("missing", "not a file: " + relp)
    limit = int(req["max_bytes"])
    with open(full, "rb") as fh:
        data = fh.read(limit + 1)
    truncated = len(data) > limit
    sys.stdout.write(json.dumps({"ok": True, "path": relp, "content": data[:limit].decode("utf-8", "replace"),
                                 "truncated": truncated}))
elif op in ("write", "replace"):
    full, relp = resolve(req["path"], for_write=True)
    if os.path.isdir(full):
        fail("path", "path is a directory")
    old = None
    if os.path.isfile(full):
        with open(full, "r", encoding="utf-8", errors="replace", newline="") as fh:
            old = fh.read()
    if op == "write":
        new = req["content"]
    else:
        if old is None:
            fail("missing", "not a file: " + relp)
        count = old.count(req["old"]) if req["old"] else 0
        if count != 1:
            fail("match", "old text occurs %d times (must occur exactly once)" % count)
        new = old.replace(req["old"], req["new"], 1)
    os.makedirs(os.path.dirname(full) or ROOT, exist_ok=True)
    with open(full, "w", encoding="utf-8", newline="") as fh:
        fh.write(new)
    sys.stdout.write(json.dumps({"ok": True, "path": relp, "old": old, "new": new}))
elif op == "list":
    full, relp = resolve(req["path"])
    if not os.path.isdir(full):
        fail("missing", "not a directory: " + relp)
    out = []
    for name in sorted(os.listdir(full))[: int(req["limit"])]:
        p = os.path.join(full, name)
        if os.path.islink(p):
            kind = "symlink"
        elif os.path.isdir(p):
            kind = "dir"
        else:
            kind = "file" if os.path.isfile(p) else "other"
        size = os.lstat(p).st_size if kind != "dir" else 0
        out.append({"name": name, "kind": kind, "size": size})
    sys.stdout.write(json.dumps({"ok": True, "path": relp, "entries": out}))
else:
    fail("usage", "unknown op")
"""
