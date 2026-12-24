"""Static checks on generated and repaired programs.

Two questions are answered without running anything:
1. Does the program touch the file system, the shell, or the network?
2. Did a repair change the problem data rather than the model?

The second check follows the repair guardrail of ReLoop (MIT License). ReLoop protects an external
`data` dict; OptGraph programs hard-code their data, so numeric literals are compared instead.
These checks reduce accidents. They are not a sandbox.
"""

import ast
import re
from collections import Counter

FORBIDDEN_MODULES = {
    "os", "subprocess", "shutil", "socket", "requests", "urllib", "http", "ftplib", "ctypes",
    "multiprocessing", "importlib", "pickle", "pathlib", "tempfile", "glob",
}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint"}
# Values that appear in almost any program and say nothing about the problem data.
TRIVIAL_NUMBERS = {0.0, 1.0, -1.0, 2.0, 100.0}


def unsafe_operations(code):
    """List forbidden imports and calls. Code with a syntax error is left to the execution step."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return []
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            names = []
        found += [f"line {node.lineno}: import {name}" for name in names if name.split(".")[0] in FORBIDDEN_MODULES]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            found.append(f"line {node.lineno}: call {node.func.id}()")
    return found


def text_numbers(text):
    """Numbers written with digits in a problem statement; percentages also count as fractions."""
    numbers = set()
    for match in re.finditer(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s*%)?", text or ""):
        value = float(match.group(1).replace(",", "") + (match.group(2) or ""))
        numbers.add(value)
        if match.group(3):
            numbers.add(round(value / 100, 12))
    return numbers


def code_numbers(code):
    """Counter of absolute numeric literals in a program."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return Counter()
    return Counter(
        abs(float(node.value)) for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    )


def data_changes(original, repaired, problem_text):
    """Problem data lost or replaced by a repair.

    Only numbers written in the problem statement are protected, so a repair may still drop an
    invented constant. Scaled units (100 vs 100000) can trigger this check; treat it as evidence.
    """
    stated = text_numbers(problem_text) - TRIVIAL_NUMBERS
    before, after = set(code_numbers(original)), set(code_numbers(repaired))
    return sorted((stated & before) - after)


def repair_violations(original, repaired, problem_text):
    issues = [f"forbidden operation, {item}" for item in unsafe_operations(repaired)]
    lost = data_changes(original, repaired, problem_text)
    if lost:
        issues.append("problem data removed or altered: " + ", ".join(f"{value:g}" for value in lost))
    return issues
