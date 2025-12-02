#!/usr/bin/env python3
"""
Combine the contents of a script and the local files it references.

Usage:
    python3 combine_all_dependents.py <entry_file> [additional_entry_files...]

Given an entry file (e.g., scripts/run_all_baselines.sh), this script walks
through the bash/python/config files it references (recursively) and prints
each file with a header showing its path.
"""

from __future__ import annotations

import ast
import glob
import re
import signal
import sys
from pathlib import Path
from typing import Iterable, List, Set

# Simple patterns to find path-like strings and `python -m` module calls.
PATH_PATTERN = re.compile(
    r"(?P<path>[A-Za-z0-9_./\\*-]+?\.(?:sh|py|ya?ml|json|cfg|ini|toml))"
)
MODULE_PATTERN = re.compile(
    r"python(?:\d*(?:\.\d+)?)?\s+-m\s+(?P<module>[A-Za-z0-9_.]+)"
)

# Avoid BrokenPipeError noise when piping output (e.g., to `head`).
try:
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
except (AttributeError, ValueError):
    # AttributeError: platform without SIGPIPE. ValueError: signal only works in main thread.
    pass


def normalize_path(raw: str) -> str:
    """Remove surrounding quotes and whitespace from a discovered path string."""
    return raw.strip().strip("'\"")


def resolve_candidate_paths(candidate: str, base_path: Path, root_dir: Path) -> List[Path]:
    """
    Resolve a candidate path or glob pattern to actual files within the repo.
    Paths are resolved relative to the file that referenced them.
    """
    candidate = normalize_path(candidate)
    if not candidate:
        return []

    base_dir = base_path.parent
    raw_path = Path(candidate)
    candidate_paths: List[Path]
    if raw_path.is_absolute():
        candidate_paths = [raw_path.resolve()]
    else:
        candidate_paths = [
            (base_dir / raw_path).resolve(),
            (root_dir / raw_path).resolve(),
        ]

    paths: List[Path] = []
    seen: Set[Path] = set()
    has_glob = any(char in candidate for char in "*?[")
    match_seen: Set[Path] = set()

    for base_candidate in candidate_paths:
        if base_candidate in seen:
            continue
        seen.add(base_candidate)
        if has_glob:
            for match in glob.glob(str(base_candidate), recursive=True):
                match_path = Path(match)
                if (
                    match_path.is_file()
                    and match_path.is_relative_to(root_dir)
                    and match_path not in match_seen
                ):
                    match_seen.add(match_path)
                    paths.append(match_path)
        else:
            if base_candidate.is_file() and base_candidate.is_relative_to(root_dir):
                paths.append(base_candidate)
    return paths


def module_to_paths(module_name: str, root_dir: Path) -> List[Path]:
    """
    Convert a module path like `maestro.training.train_supervised` to file paths.
    Returns the module file and/or its __init__ if they exist locally.
    """
    parts = module_name.split(".")
    paths: List[Path] = []
    module_file = root_dir.joinpath(*parts).with_suffix(".py")
    if module_file.is_file():
        paths.append(module_file)
    init_file = root_dir.joinpath(*parts, "__init__.py")
    if init_file.is_file():
        paths.append(init_file)
    return paths


def iter_path_strings(text: str) -> Iterable[str]:
    """Yield path-like strings found in a blob of text."""
    for match in PATH_PATTERN.finditer(text):
        yield match.group("path")


def extract_shell_dependencies(text: str, file_path: Path, root_dir: Path) -> Set[Path]:
    """
    Extract dependencies from a shell script by scanning for:
    - path-like strings with known extensions
    - python -m module calls that point to local modules
    """
    deps: Set[Path] = set()
    for path_str in iter_path_strings(text):
        for resolved in resolve_candidate_paths(path_str, file_path, root_dir):
            deps.add(resolved)

    for match in MODULE_PATTERN.finditer(text):
        mod = match.group("module")
        for path in module_to_paths(mod, root_dir):
            deps.add(path)

    return deps


def resolve_relative_import(module: str | None, level: int, file_path: Path, root_dir: Path) -> List[str]:
    """
    Resolve a relative import into absolute module names.
    Returns module name strings (dotted) to be converted into file paths later.
    """
    try:
        rel_parts = file_path.relative_to(root_dir).with_suffix("").parts
    except ValueError:
        # File is outside root_dir; skip.
        return []

    package_parts = list(rel_parts[:-1])  # drop filename
    if level > 0:
        if level - 1 > len(package_parts):
            return []
        prefix_parts = package_parts[: len(package_parts) - (level - 1)]
    else:
        prefix_parts = []

    if module:
        target_parts = prefix_parts + module.split(".")
        return [".".join(target_parts)]
    if module == "":
        # Caller wants just the package prefix for alias-based resolution.
        joined = ".".join(prefix_parts)
        return [joined] if joined else []
    return []


def extract_python_imports(file_path: Path, text: str, root_dir: Path) -> Set[str]:
    """Parse Python imports from the AST and return module name strings."""
    imports: Set[str] = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return imports

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module is None and node.level == 0:
                continue
            if node.module and node.level == 0:
                imports.add(node.module)
            elif node.module:
                resolved = resolve_relative_import(node.module, node.level, file_path, root_dir)
                imports.update(resolved)
            else:
                resolved_base = resolve_relative_import("", node.level, file_path, root_dir)
                base_prefix = resolved_base[0] if resolved_base else ""
                for alias in node.names:
                    name = alias.name.split(".")
                    dotted = ".".join([p for p in [base_prefix, *name] if p])
                    if dotted:
                        imports.add(dotted)
    return imports


def extract_python_dependencies(text: str, file_path: Path, root_dir: Path) -> Set[Path]:
    """Extract dependencies from a Python file (imports and path-like strings)."""
    deps: Set[Path] = set()
    for mod in extract_python_imports(file_path, text, root_dir):
        for path in module_to_paths(mod, root_dir):
            deps.add(path)

    for path_str in iter_path_strings(text):
        for resolved in resolve_candidate_paths(path_str, file_path, root_dir):
            deps.add(resolved)

    return deps


def extract_dependencies(file_path: Path, root_dir: Path) -> Set[Path]:
    """Dispatch dependency extraction based on file type."""
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return set()

    suffix = file_path.suffix.lower()
    if suffix == ".py":
        return extract_python_dependencies(text, file_path, root_dir)
    if suffix == ".sh":
        return extract_shell_dependencies(text, file_path, root_dir)
    # For config/other files, only scan for embedded path references.
    deps: Set[Path] = set()
    for path_str in iter_path_strings(text):
        for resolved in resolve_candidate_paths(path_str, file_path, root_dir):
            deps.add(resolved)
    return deps


def print_file_with_header(file_path: Path, root_dir: Path) -> None:
    """Print a header and the file's contents to stdout."""
    rel_path = file_path.relative_to(root_dir) if file_path.is_relative_to(root_dir) else file_path
    header = f"===== {rel_path} ====="
    print(header)
    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"[Could not read {file_path}: {exc}]")
    else:
        print(content.rstrip("\n"))
    print()  # blank line between files


def walk_dependencies(entry_paths: List[Path], root_dir: Path) -> List[Path]:
    """Depth-first traversal of dependencies, avoiding repeats."""
    visited: Set[Path] = set()
    ordered: List[Path] = []

    def _visit(path: Path) -> None:
        if path in visited:
            return
        if not path.is_file():
            return
        visited.add(path)
        ordered.append(path)
        for dep in sorted(extract_dependencies(path, root_dir)):
            _visit(dep)

    for entry in entry_paths:
        _visit(entry)
    return ordered


def parse_args(argv: List[str]) -> List[Path]:
    if len(argv) < 2:
        print("Usage: python3 combine_all_dependents.py <entry_file> [additional_entry_files...]", file=sys.stderr)
        sys.exit(1)
    root_dir = Path.cwd()
    return [(root_dir / arg).resolve() for arg in argv[1:]]


def main(argv: List[str]) -> None:
    root_dir = Path.cwd().resolve()
    entry_paths = parse_args(argv)
    missing = [p for p in entry_paths if not p.is_file()]
    if missing:
        for p in missing:
            print(f"[Skipping missing file: {p}]", file=sys.stderr)
        entry_paths = [p for p in entry_paths if p.is_file()]
    if not entry_paths:
        sys.exit(1)

    ordered = walk_dependencies(entry_paths, root_dir)
    for path in ordered:
        print_file_with_header(path, root_dir)


if __name__ == "__main__":
    main(sys.argv)
