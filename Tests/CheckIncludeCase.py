"""Report quoted includes that match a project file only if case is ignored."""
import collections
import pathlib
import posixpath
import re
import sys

root = pathlib.Path(sys.argv[1]).resolve()
paths = []
for folder in ("Src", "App", "Tests"):
    for entry in (root / folder).rglob("*"):
        if entry.is_file():
            paths.append(entry.relative_to(root).as_posix())
lookup = {name.lower(): name for name in paths}
counts = collections.Counter()
for name in sorted(paths):
    if not name.endswith((".c", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".cu", ".cuh", ".mm", ".inc")):
        continue
    lines = (root / name).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    for number, line in enumerate(lines, 1):
        match = re.match(r'^\s*#\s*include\s*"([^"]+)"', line)
        if not match:
            continue
        header = match.group(1)
        for base in (posixpath.dirname(name), "Src", "App", ".", "Tests"):
            requested = posixpath.normpath(posixpath.join(base, header))
            actual = lookup.get(requested.lower())
            if actual:
                if actual != requested:
                    counts[header] += 1
                    print(f"{name}:{number} {header} -> {actual}")
                break
for path in ("CMakeLists.txt", "Tests/CMakeLists.txt"):
    for number, line in enumerate((root / path).read_text(encoding="utf-8-sig").splitlines(), 1):
        for item in re.findall(r"(?:Src|App|Tests)/[a-zA-Z0-9_./+-]+", line):
            target = lookup.get(item.lower())
            if target and target != item:
                counts[item] += 1
                print(f"{path}:{number} {item} -> {target}")
print("Mismatches", sum(counts.values()), counts.most_common())

sys.exit(int(bool(counts)))
