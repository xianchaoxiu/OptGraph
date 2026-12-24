"""Behavioral evidence for the validation agent, computed without an LLM.

A program can run, return a finite value, and still ignore part of the problem. Following the
perturbation tests of ReLoop (MIT License), each parameter is changed and the program is run
again. A parameter that never moves the objective is reported as inert. Numbers that occur in the
problem statement but not in the code are reported as missing.

ReLoop perturbs an external data dict and lets an LLM name the candidate constraints. Here the
parameters are located by AST and each one is scaled down and up, because one direction alone cannot separate a
slack constraint from an absent one. Findings are evidence for the reviewer, never a verdict: a
constraint may be redundant for the given data.
"""

import ast
from concurrent.futures import ThreadPoolExecutor

from code_safety import TRIVIAL_NUMBERS, code_numbers, text_numbers
from execution_tools import execute_generated_code, extract_optimal_value

FACTORS = (0.01, 100.0)
MIN_RELATIVE_CHANGE = 1e-6
# Solver and formatting settings are not problem data.
SKIPPED_CALLS = {"print", "range", "round", "PULP_CBC_CMD", "format", "enumerate", "isclose"}
SKIPPED_KEYWORDS = {"msg", "timeLimit", "gapRel", "gapAbs", "threads", "tol", "maxiter", "options", "method", "seed"}
SKIPPED_NAMES = {"m", "bigm", "big_m", "eps", "epsilon", "tol", "tolerance", "seed", "timeout", "max_iter", "maxiter"}


def data_groups(code):
    """Numeric literals grouped by parameter: [(name, [(line, column, end column, value), ...]), ...].

    A parameter is one assignment, one default argument, or one field of a nested data dict. Single
    array entries are often slack in a correct model, so entries are not tested one by one. A
    literal written directly inside an expression forms its own group.
    """
    groups = {}

    def add(node, name):
        value = node.value
        if (
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and abs(value) not in (0, 1) and node.lineno == node.end_lineno
        ):
            key = name or f"line {node.lineno}, column {node.col_offset}"
            groups.setdefault(key, []).append((node.lineno, node.col_offset, node.end_col_offset, value))

    def visit(node, name=None):
        if isinstance(node, ast.Constant):
            add(node, name)
            return
        if isinstance(node, ast.Call):
            called = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if called in SKIPPED_CALLS:
                return
            name = None
        if isinstance(node, ast.keyword) and node.arg in SKIPPED_KEYWORDS:
            return
        if isinstance(node, ast.JoinedStr):
            return
        if isinstance(node, ast.Subscript):      # x[3]: an index, not a coefficient
            visit(node.value, name)
            return
        if isinstance(node, ast.Dict):           # keys are labels
            nested = any(isinstance(value, (ast.Dict, ast.List, ast.Tuple)) for value in node.values)
            for key, value in zip(node.keys, node.values):
                field = isinstance(key, ast.Constant) and isinstance(key.value, str) and nested and name
                visit(value, f"{name}[{key.value!r}]" if field else name)
            return
        if isinstance(node, ast.Assign):
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if any(item.lower() in SKIPPED_NAMES for item in names):
                return
            literal = isinstance(node.value, (ast.Constant, ast.Dict, ast.List, ast.Tuple, ast.UnaryOp))
            visit(node.value, names[0] if names and literal else None)
            return
        if isinstance(node, ast.FunctionDef):
            arguments = [*node.args.posonlyargs, *node.args.args]
            defaults = [None] * (len(arguments) - len(node.args.defaults)) + node.args.defaults
            pairs = [*zip(arguments, defaults), *zip(node.args.kwonlyargs, node.args.kw_defaults)]
            for argument, default in pairs:
                if default is not None and argument.arg.lower() not in SKIPPED_NAMES:
                    visit(default, argument.arg)
            for child in node.body:
                visit(child)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, name)

    visit(ast.parse(code))
    return list(groups.items())


def data_literals(code):
    return [literal for _, literals in data_groups(code) for literal in literals]


def rewrite_literals(code, factors):
    """Multiply literals in place; `factors` maps a literal from data_groups() to its factor."""
    lines = [line.encode("utf-8") for line in code.split("\n")]      # AST columns are byte offsets
    for (line, start, end, value), factor in sorted(factors.items(), reverse=True):
        scaled = value * factor
        if isinstance(value, int) and (factor not in FACTORS or float(scaled).is_integer()):
            scaled = round(scaled)
        raw = lines[line - 1]
        lines[line - 1] = raw[:start] + repr(scaled).encode() + raw[end:]
    return b"\n".join(lines).decode("utf-8")


def check_behavior(code, problem_text, base_value, timeout_seconds=30, max_parameters=12, workers=4, run=execute_generated_code):
    """Return {'tested', 'inert', 'missing_numbers', 'skipped'} for one executed program."""
    stated = text_numbers(problem_text)
    present = set(code_numbers(code))
    missing = sorted(
        value for value in stated - TRIVIAL_NUMBERS
        if not any(round(candidate, 9) in present for candidate in (value, value / 100, value * 100, value / 1000, value * 1000))
    )
    try:
        groups = data_groups(code)
    except SyntaxError:
        return {"tested": 0, "inert": [], "missing_numbers": missing, "skipped": 0}
    # Parameters whose values are stated in the problem come first.
    groups.sort(key=lambda group: not any(abs(literal[3]) in stated for literal in group[1]))
    selected = groups[:max_parameters]

    def moves_objective(job):
        literals, factor = job
        result = run(rewrite_literals(code, dict.fromkeys(literals, factor)), timeout_seconds)
        value = extract_optimal_value(result["stdout"]) if result["success"] else None
        if value is None:                          # infeasible, unbounded, or crashed: the parameter is in use
            return True
        return abs(value - base_value) > MIN_RELATIVE_CHANGE * max(1.0, abs(base_value))

    jobs = [(literals, factor) for _, literals in selected for factor in FACTORS]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        moved = list(pool.map(moves_objective, jobs))
    lines = code.split("\n")
    inert = [
        {"parameter": name, "line": literals[0][0], "source": lines[literals[0][0] - 1].strip()[:160]}
        for index, (name, literals) in enumerate(selected) if not any(moved[2 * index: 2 * index + 2])
    ]
    return {"tested": len(selected), "inert": inert, "missing_numbers": missing, "skipped": len(groups) - len(selected)}


def format_behavior_report(report):
    if not report:
        return "未启用行为验证。"
    lines = [f"对 {report['tested']} 个参数分别整体缩小和放大 100 倍后重新求解（另有 {report['skipped']} 个未测）。"]
    if report["inert"]:
        lines.append("以下参数两个方向都不改变目标值，对应约束可能未生效（也可能本来就是冗余约束）：")
        lines += [f"- {item['parameter']}（第 {item['line']} 行：{item['source']}）" for item in report["inert"]]
    if report["missing_numbers"]:
        lines.append("题目中出现、代码中没有的数字：" + ", ".join(f"{value:g}" for value in report["missing_numbers"][:20]))
    if not report["inert"] and not report["missing_numbers"]:
        lines.append("没有发现未生效的参数或遗漏的数字。")
    lines.append("这些只是线索，请结合题意判断，不要仅凭此项否定模型。")
    return "\n".join(lines)
