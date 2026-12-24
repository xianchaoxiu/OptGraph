"""Execution, result parsing, and the evidence gate shared by all three workflows.

The main workflow and the two retrieval controls used to carry private copies of these
functions. Keeping one copy means an ablation differs only in the component it ablates.
"""

import math
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional

from code_safety import unsafe_operations
from local_config import enabled, solver_environment


# Programs with file, system, or network operations are not run; the reason goes back as stderr.
CODE_SAFETY_CHECK = enabled("OPTGRAPH_CODE_SAFETY", True)


# 1,234.5 / 1234.5 / -1.2e6 / .5   (a comma counts only as a thousands separator)
NUMBER = r"([+-]?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d*)?(?:[eE][+-]?\d+)?|[+-]?\.\d+(?:[eE][+-]?\d+)?)"

_NONE_PATTERNS = [
    r"result\s*[:：]\s*none\b",
    r"最优值\s*[:：]\s*none\b",
    r"目标值\s*[:：]\s*none\b",
    r"optimal value\s*[:：]?\s*none\b",
    r"objective value\s*[:：]?\s*none\b",
]
# Tried in order; the last match of the first pattern that hits is returned.
_VALUE_PATTERNS = [
    rf"result\s*[:：]\s*{NUMBER}",
    *[
        rf"{label}\s*[:：]\s*{NUMBER}"
        for label in (
            "最优总利润", "最优值", "目标值", "最优目标值", "最小总成本", "最大总利润",
            "最小成本", "最大利润", "最小总时间", "最大收益",
        )
    ],
    rf"objective value\s*[:：]?\s*{NUMBER}",
    rf"optimal value\s*[:：]?\s*{NUMBER}",
    rf"optimal objective\s*[:：]?\s*{NUMBER}",
    rf"Obj\s+{NUMBER}",
    rf"Best objective\s+{NUMBER}",
]


def _as_text(value: Any) -> str:
    """TimeoutExpired carries bytes on POSIX even when text=True."""
    if value is None:
        return ""
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def extract_optimal_value(stdout_text: str) -> Optional[float]:
    """Read the reported objective value from solver output; None when there is no finite value."""
    text = (stdout_text or "").strip()
    if not text:
        return None
    text = text.replace("−", "-").replace("—", "-").replace("–", "-")
    if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in _NONE_PATTERNS):
        return None
    patterns = list(_VALUE_PATTERNS)
    if re.search(r"\boptimal\b", text, flags=re.IGNORECASE):
        patterns += [rf"最优.*?{NUMBER}", rf"目标.*?{NUMBER}"]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if matches:
            number = float(matches[-1].replace(",", ""))
            return number if math.isfinite(number) else None
    return None


def execute_generated_code(code_text: str, timeout_seconds: int = 30) -> Dict[str, Any]:
    """Run generated code in a child process without API keys and always clean up the temp file."""
    blocked = unsafe_operations(code_text) if CODE_SAFETY_CHECK else []
    if blocked:
        return {
            "success": False, "returncode": None, "stdout": "",
            "stderr": "程序未执行，含有不允许的操作：" + "; ".join(blocked), "timed_out": False, "temp_file_path": None,
        }
    path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as stream:
            path = stream.name
            stream.write((code_text or "").strip())
        env = solver_environment()
        env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        process = subprocess.run(
            [sys.executable, path], capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, timeout=timeout_seconds,
        )
        return {
            "success": process.returncode == 0, "returncode": process.returncode,
            "stdout": process.stdout, "stderr": process.stderr, "timed_out": False, "temp_file_path": path,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "success": False, "returncode": None, "stdout": _as_text(exc.stdout),
            "stderr": _as_text(exc.stderr) or f"代码执行超时，超过 {timeout_seconds} 秒。",
            "timed_out": True, "temp_file_path": path,
        }
    finally:
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass


def apply_evidence_gate(review: Dict[str, Any], execution: Optional[Dict[str, Any]], value: Optional[float]) -> Dict[str, Any]:
    """Reject a reviewer verdict that the execution does not support.

    `finish` needs a successful run that printed a finite value; `no_solution` needs a successful
    run (the solver has to report the status). Otherwise the verdict becomes a repair request.
    Idea from the tool-evidence check in EvoOR-Agent; reimplemented here.
    """
    executed = bool((execution or {}).get("success"))
    target = review.get("retry_target")
    if target == "finish" and executed and value is not None:
        return review
    if target == "no_solution" and executed:
        return review
    if target not in {"finish", "no_solution"}:
        return review
    reason = "程序未成功执行" if not executed else "程序执行成功但没有输出可解析的数值结果"
    return {
        **review,
        "overall_passed": False,
        "execution_passed": executed,
        "retry_target": "repair",
        "reason_category": "evidence_gate",
        "code_error_type": "output_parse" if executed else "runtime",
        "feedback": (
            f"审查结论为 {target}，但{reason}，结论缺少执行证据。请修复代码，"
            '最优时输出 print("result:", value)，否则输出 result: None。'
            f"原审查意见：{review.get('feedback', '')}"
        ),
    }
