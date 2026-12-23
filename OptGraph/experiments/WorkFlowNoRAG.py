import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union
from typing_extensions import TypedDict

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

from experiments.workflow_support import ROOT, configure_run
from local_config import get_setting, openai_base_url, require_api_key, solver_environment

# =====================================
# 0. 环境配置（集中管理）
# =====================================

# ===== 主流程模型配置 =====
MODELING_MODEL = "gpt-5.1"      # 建模模型
CODING_MODEL = "gpt-5.1"        # 代码模型
JUDGE_MODEL = "gemini-3.1-pro-preview"               # 检测模型

# 模型名 -> provider 自动映射
MODEL_PROVIDER_MAP = {
    "gpt-4.1": "openai",
    "gpt-5.1": "openai",
    "gpt-5.4": "openai",
    "gpt-4o": "openai",
    "gpt-4o-mini": "openai",
    "deepseek-chat": "deepseek",
    "deepseek-reasoner": "deepseek",
    "MiniMax-M2.5": "minimax",
    "minimax-M2.7": "minimax",
    "gemini-3.1-pro-preview": "gemini",
}


def infer_provider_from_model(model_name: str) -> str:
    provider = MODEL_PROVIDER_MAP.get(model_name)
    if not provider:
        raise ValueError(
            f"模型 {model_name} 未在 MODEL_PROVIDER_MAP 中配置 provider，请先补充映射。"
        )
    return provider


PROVIDER_MODELING = infer_provider_from_model(MODELING_MODEL)
PROVIDER_CODING = infer_provider_from_model(CODING_MODEL)
PROVIDER_JUDGE = infer_provider_from_model(JUDGE_MODEL)

# ===== 数据集配置 =====
DATASET_FILENAME = get_setting("DATASET_FILENAME", "NL4OPT_old.csv")
QUERY_COLUMN = get_setting("QUERY_COLUMN", "Query")

# ===== 运行配置 =====
AUTO_RUN_CODE = True
EXECUTION_TIMEOUT = 60
MAX_SAMPLES = int(os.getenv("MAX_SAMPLES", "0")) or None
START_SOURCE_ROW = int(os.getenv("START_SOURCE_ROW", "0")) or None
END_SOURCE_ROW = int(os.getenv("END_SOURCE_ROW", "0")) or None
RETRY_FROM_RESULT_PATH = os.getenv("RETRY_FROM_RESULT_PATH", "").strip() or None
RETRY_ROWS_PATH = os.getenv("RETRY_ROWS_PATH", "").strip() or None

ENABLE_VALIDATION_AGENT = os.getenv("ENABLE_VALIDATION_AGENT", "1").lower() not in {"0", "false", "no", "off"}

# 重试上限
MAX_MODEL_RETRIES = 2
MAX_CODE_RETRIES = 2
MAX_REPAIR_RETRIES = 2
LLM_API_MAX_ATTEMPTS = int(os.getenv("LLM_API_MAX_ATTEMPTS", "3"))
LLM_API_RETRY_SLEEP_SECONDS = float(os.getenv("LLM_API_RETRY_SLEEP_SECONDS", "4"))

# ===== 时间戳 =====
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# =====================================
# 1. 路径配置
# =====================================

BASE_DIR = str(ROOT)

DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
DATASET_PATH = get_setting("DATASET_PATH").strip() or os.path.join(DATASET_DIR, DATASET_FILENAME)

DATASET_NAME = os.path.splitext(os.path.basename(DATASET_PATH))[0]
LLM_NAME = (
    f"model_{MODELING_MODEL}"
    f"__{'with_validation' if ENABLE_VALIDATION_AGENT else 'no_validation'}"
    f"__judge_{JUDGE_MODEL}"
)

LOG_ROOT_DIR = os.path.join(BASE_DIR, "LOG")
RESULT_ROOT_DIR = os.path.join(BASE_DIR, "RESULT")

LOG_DIR = os.path.join(LOG_ROOT_DIR, f"{DATASET_NAME}_{LLM_NAME}_{TIMESTAMP}")
RESULT_DIR = os.path.join(RESULT_ROOT_DIR, f"{DATASET_NAME}_{LLM_NAME}_{TIMESTAMP}")

RESULT_FILE_PATH = os.path.join(
    RESULT_DIR,
    f"{DATASET_NAME}_{LLM_NAME}_result_{TIMESTAMP}.csv"
)
RESULT_DETAIL_FILE_PATH = os.path.join(
    RESULT_DIR,
    f"{DATASET_NAME}_{LLM_NAME}_evaluated_raw_{TIMESTAMP}.csv"
)

# =====================================
# 2. 通用工具函数
# =====================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def sanitize_filename(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r'[<>:"/\\|?*]+', "_", text)
    text = re.sub(r"\s+", "_", text)
    return text


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            try:
                stream.write(data)
            except UnicodeEncodeError:
                encoding = getattr(stream, "encoding", None) or "utf-8"
                safe_data = data.encode(encoding, errors="replace").decode(encoding, errors="replace")
                stream.write(safe_data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def save_text_file(file_path: str, content: str) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)


def save_json_file(file_path: str, data: Dict[str, Any]) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def init_result_csv(result_file_path: str) -> None:
    if not os.path.exists(result_file_path):
        with open(result_file_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["result"])


def init_result_detail_csv(result_file_path: str) -> None:
    if not os.path.exists(result_file_path):
        with open(result_file_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "problem_id",
                    "row_index",
                    "prediction",
                    "status",
                    "error_type",
                    "error_message",
                ],
            )
            writer.writeheader()


def append_result_value(result_file_path: str, value: Union[float, str, None]) -> None:
    with open(result_file_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if value == "Code Error":
            writer.writerow(["Code Error"])
        elif value is None:
            writer.writerow(["No Best Solution"])
        else:
            writer.writerow([value])


def classify_error_type(message: str) -> str:
    text = (message or "").lower()
    if "quota_not_enough" in text or "余额不足" in message:
        return "api_error"
    if "timeout" in text or "timed out" in text:
        return "api_error"
    if "json" in text or "parse" in text or "validation" in text:
        return "parse_error"
    if "traceback" in text or "exception" in text:
        return "framework_error"
    return "code_error"


def append_result_detail(
    result_file_path: str,
    row_data: Dict[str, Any],
    prediction: Union[float, str, None],
    status: str,
    error_type: str = "",
    error_message: str = "",
) -> None:
    init_result_detail_csv(result_file_path)
    row_index = row_data.get("_row_index", "")
    if row_data.get("Problem") or row_data.get("count"):
        problem_id = row_data.get("Problem") or row_data.get("count")
    elif str(row_index).isdigit():
        problem_id = f"prob_{int(row_index) - 1}"
    else:
        problem_id = ""
    prediction_text = "No Best Solution" if prediction is None else str(prediction)
    with open(result_file_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "problem_id",
                "row_index",
                "prediction",
                "status",
                "error_type",
                "error_message",
            ],
        )
        writer.writerow({
            "problem_id": problem_id,
            "row_index": row_index,
            "prediction": prediction_text,
            "status": status,
            "error_type": error_type,
            "error_message": error_message,
        })


def load_queries_from_csv(csv_path: str, query_column: str = "Query") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV 文件没有表头，无法读取。")
        if query_column not in reader.fieldnames:
            raise ValueError(f"CSV 文件中未找到列 {query_column}，当前列为: {reader.fieldnames}")
        for idx, row in enumerate(reader, start=2):
            query_text = (row.get(query_column) or "").strip()
            if not query_text:
                continue
            row["_row_index"] = idx
            rows.append(row)
    return rows


def load_retry_source_rows(result_path: str) -> set:
    retry_rows = set()
    if not result_path or not os.path.exists(result_path):
        return retry_rows
    with open(result_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        field = "result"
        if reader.fieldnames and field not in reader.fieldnames:
            field = reader.fieldnames[0]
        for idx, row in enumerate(reader, start=1):
            value = (row.get(field) or "").strip().lower()
            if value in {"", "code error", "no best solution", "none", "nan"}:
                retry_rows.add(idx)
    return retry_rows


def load_retry_rows_path(rows_path: str) -> set:
    retry_rows = set()
    if not rows_path or not os.path.exists(rows_path):
        return retry_rows

    with open(rows_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return retry_rows

        candidates = [
            "source_row",
            "row_index",
            "dataset_index",
            "index",
            "row",
        ]
        field = next((name for name in candidates if name in reader.fieldnames), None)
        if field is None:
            field = reader.fieldnames[0]

        for row in reader:
            raw_value = (row.get(field) or "").strip()
            if not raw_value:
                continue
            match = re.search(r"\d+", raw_value)
            if match:
                retry_rows.add(int(match.group(0)))

    return retry_rows


def filter_rows_for_run(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    selected = rows
    if START_SOURCE_ROW is not None:
        selected = [
            row for row in selected
            if str(row.get("_row_index", "")).isdigit() and int(row["_row_index"]) - 1 >= START_SOURCE_ROW
        ]
    if END_SOURCE_ROW is not None:
        selected = [
            row for row in selected
            if str(row.get("_row_index", "")).isdigit() and int(row["_row_index"]) - 1 <= END_SOURCE_ROW
        ]
    if RETRY_FROM_RESULT_PATH:
        retry_rows = load_retry_source_rows(RETRY_FROM_RESULT_PATH)
        selected = [
            row for row in selected
            if str(row.get("_row_index", "")).isdigit() and int(row["_row_index"]) - 1 in retry_rows
        ]
        print(f"Retry mode: loaded {len(retry_rows)} failed/missing rows from {RETRY_FROM_RESULT_PATH}")
    if RETRY_ROWS_PATH:
        retry_rows = load_retry_rows_path(RETRY_ROWS_PATH)
        selected = [
            row for row in selected
            if str(row.get("_row_index", "")).isdigit() and int(row["_row_index"]) - 1 in retry_rows
        ]
        print(f"Retry rows mode: loaded {len(retry_rows)} rows from {RETRY_ROWS_PATH}")
    if MAX_SAMPLES is not None:
        selected = selected[:MAX_SAMPLES]
    return selected


def clean_llm_code(raw_text: str) -> str:
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```python"):
        cleaned = cleaned[len("```python"):]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def extract_json_text(raw_text: str) -> str:
    """
    从 LLM 输出中尽量稳健地提取 JSON 文本。
    优先去掉 markdown 代码块；若仍有包裹文本，则截取最外层 {...}。
    """
    cleaned = (raw_text or "").strip()

    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start:end + 1].strip()

    return cleaned


def parse_llm_json_loose(raw_text: str) -> Dict[str, Any]:
    """
    宽松解析 LLM 输出的 JSON：
    1. 先提取 JSON 主体
    2. 先用 json.loads
    3. 失败后做轻量修复再 loads
    4. 再失败则尝试 ast.literal_eval
    """
    import ast

    cleaned = extract_json_text(raw_text)

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    repaired = cleaned.strip()

    # 去掉常见省略号
    repaired = repaired.replace("…", "")
    repaired = repaired.replace("...", "")

    # 去掉行尾多余逗号
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)

    # 替换 Python 风格常量
    repaired = re.sub(r"\bNone\b", "null", repaired)
    repaired = re.sub(r"\bTrue\b", "true", repaired)
    repaired = re.sub(r"\bFalse\b", "false", repaired)

    try:
        return json.loads(repaired)
    except Exception:
        pass

    try:
        obj = ast.literal_eval(repaired)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    try:
        json.loads(cleaned)
    except Exception as e1:
        try:
            json.loads(repaired)
        except Exception as e2:
            raise ValueError(
                "LLM 输出无法解析为 JSON。\n"
                f"[原始提取文本前1200字符]\n{cleaned[:1200]}\n\n"
                f"[轻量修复后前1200字符]\n{repaired[:1200]}\n\n"
                f"[原始解析错误] {e1}\n"
                f"[修复后解析错误] {e2}"
            )

    raise ValueError(f"LLM 输出无法解析为 JSON：{cleaned[:1200]}")


def normalize_model_json(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    对建模 JSON 做宽松清洗：
    - 只要是合法 JSON，就尽量规范到可被 Pydantic 接受
    - 尽量保留信息，而不是过早失败
    """
    if not isinstance(data, dict):
        return data

    data.setdefault("problem_summary", "")
    data.setdefault("problem_type", "")
    data.setdefault("objective", {})
    data.setdefault("sets", [])
    data.setdefault("parameters", [])
    data.setdefault("decision_variables", [])
    data.setdefault("constraints", [])
    data.setdefault("assumptions", [])
    data.setdefault("required_data_fields", [])
    data.setdefault("recommended_python_package", "pulp")

    # objective
    if not isinstance(data["objective"], dict):
        data["objective"] = {
            "name": "目标函数",
            "sense": "maximize",
            "description": str(data["objective"]),
            "expression": "",
            "latex": "",
            "components": [],
        }
    else:
        obj = data["objective"]
        obj.setdefault("name", "目标函数")
        obj.setdefault("sense", "maximize")
        obj.setdefault("description", "")
        obj.setdefault("expression", "")
        obj.setdefault("latex", "")
        obj.setdefault("components", [])

        if not isinstance(obj["components"], list):
            obj["components"] = [obj["components"]]

        normalized_components = []
        for comp in obj["components"]:
            if isinstance(comp, dict):
                normalized_components.append({
                    "name": str(comp.get("name", "")),
                    "description": str(comp.get("description", "")),
                    "expression": str(comp.get("expression", "")),
                })
            else:
                normalized_components.append({
                    "name": str(comp),
                    "description": str(comp),
                    "expression": str(comp),
                })
        obj["components"] = normalized_components

    # sets
    if not isinstance(data["sets"], list):
        data["sets"] = []

    normalized_sets = []
    for item in data["sets"]:
        if isinstance(item, dict):
            normalized_item = {
                "name": str(item.get("name", "")),
                "description": str(item.get("description", "")),
                "elements_example": item.get("elements_example", []),
            }
            val = normalized_item["elements_example"]

            if val is None:
                normalized_item["elements_example"] = []
            elif isinstance(val, (list, str)):
                normalized_item["elements_example"] = val
            else:
                normalized_item["elements_example"] = [str(val)]

            normalized_sets.append(normalized_item)
        else:
            normalized_sets.append({
                "name": str(item),
                "description": "",
                "elements_example": [],
            })
    data["sets"] = normalized_sets

    # parameters
    if not isinstance(data["parameters"], list):
        data["parameters"] = []

    normalized_parameters = []
    for item in data["parameters"]:
        if isinstance(item, dict):
            normalized_parameters.append({
                "symbol": str(item.get("symbol", "")),
                "description": str(item.get("description", "")),
                "indexing": str(item.get("indexing", "")),
                "domain": str(item.get("domain", "")),
                "notes": str(item.get("notes", "")),
            })
        else:
            normalized_parameters.append({
                "symbol": str(item),
                "description": "",
                "indexing": "",
                "domain": "",
                "notes": "",
            })
    data["parameters"] = normalized_parameters

    # decision_variables
    if not isinstance(data["decision_variables"], list):
        data["decision_variables"] = []

    normalized_dvs = []
    for item in data["decision_variables"]:
        if isinstance(item, dict):
            normalized_dvs.append({
                "symbol": str(item.get("symbol", "")),
                "description": str(item.get("description", "")),
                "indexing": str(item.get("indexing", "")),
                "domain": str(item.get("domain", "")),
                "notes": str(item.get("notes", "")),
            })
        else:
            normalized_dvs.append({
                "symbol": str(item),
                "description": "",
                "indexing": "",
                "domain": "",
                "notes": "",
            })
    data["decision_variables"] = normalized_dvs

    # constraints
    if not isinstance(data["constraints"], list):
        data["constraints"] = []

    normalized_constraints = []
    for item in data["constraints"]:
        if isinstance(item, dict):
            normalized_constraints.append({
                "name": str(item.get("name", "")),
                "type": str(item.get("type", "")),
                "description": str(item.get("description", "")),
                "expression": str(item.get("expression", "")),
                "latex": str(item.get("latex", "")),
                "forall": str(item.get("forall", "")),
                "notes": str(item.get("notes", "")),
            })
        else:
            normalized_constraints.append({
                "name": str(item),
                "type": "",
                "description": "",
                "expression": "",
                "latex": "",
                "forall": "",
                "notes": "",
            })
    data["constraints"] = normalized_constraints

    # assumptions
    if not isinstance(data["assumptions"], list):
        if data["assumptions"] is None:
            data["assumptions"] = []
        else:
            data["assumptions"] = [str(data["assumptions"])]

    # required_data_fields
    if not isinstance(data["required_data_fields"], list):
        if data["required_data_fields"] is None:
            data["required_data_fields"] = []
        else:
            data["required_data_fields"] = [str(data["required_data_fields"])]

    # recommended_python_package
    data["recommended_python_package"] = "pulp"

    return data


def normalize_review_json(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    对最终 review JSON 做宽松清洗。
    """
    if not isinstance(data, dict):
        return {
            "overall_passed": False,
            "model_passed": False,
            "code_passed": False,
            "execution_passed": False,
            "retry_target": "repair",
            "reason_category": "parse_error",
            "model_error_type": "unknown",
            "code_error_type": "unknown",
            "feedback": str(data),
        }

    data.setdefault("overall_passed", False)
    data.setdefault("model_passed", False)
    data.setdefault("code_passed", False)
    data.setdefault("execution_passed", False)
    data.setdefault("retry_target", "repair")
    data.setdefault("reason_category", "unknown")
    data.setdefault("model_error_type", "none")
    data.setdefault("code_error_type", "none")
    data.setdefault("feedback", "")

    if data["retry_target"] not in {"model", "code", "repair", "finish", "no_solution"}:
        data["retry_target"] = "repair"

    allowed_model_errors = {
        "none",
        "variable_domain",
        "missing_constraint",
        "wrong_ratio",
        "invented_constraint",
        "objective_direction",
        "infeasibility_misread",
        "ambiguous_preference",
        "other",
        "unknown",
    }
    allowed_code_errors = {
        "none",
        "package",
        "syntax",
        "solver_status",
        "output_parse",
        "runtime",
        "timeout",
        "implementation_mismatch",
        "other",
        "unknown",
    }
    if data["model_error_type"] not in allowed_model_errors:
        data["model_error_type"] = "other"
    if data["code_error_type"] not in allowed_code_errors:
        data["code_error_type"] = "other"

    data["overall_passed"] = bool(data["overall_passed"])
    data["model_passed"] = bool(data["model_passed"])
    data["code_passed"] = bool(data["code_passed"])
    data["execution_passed"] = bool(data["execution_passed"])
    data["reason_category"] = str(data["reason_category"])
    data["model_error_type"] = str(data["model_error_type"])
    data["code_error_type"] = str(data["code_error_type"])
    data["feedback"] = str(data["feedback"])

    return data

# =====================================
# 3. 结果识别函数
# =====================================

def extract_optimal_value(stdout_text: str) -> Optional[float]:
    """
    从求解器/脚本 stdout 中尽量稳健地提取最优目标值。
    """

    if not stdout_text or not stdout_text.strip():
        return None

    text = stdout_text.strip()
    text = text.replace("−", "-").replace("—", "-").replace("–", "-")
    num_pattern = r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"

    none_patterns = [
        r"result\s*[:：]\s*none\b",
        r"最优值\s*[:：]\s*none\b",
        r"目标值\s*[:：]\s*none\b",
        r"optimal value\s*[:：]?\s*none\b",
        r"objective value\s*[:：]?\s*none\b",
    ]
    for pattern in none_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return None

    preferred_patterns = [
        rf"(?:result)\s*[:：]\s*{num_pattern}",
        rf"(?:最优总利润)\s*[:：]\s*{num_pattern}",
        rf"(?:最优值)\s*[:：]\s*{num_pattern}",
        rf"(?:目标值)\s*[:：]\s*{num_pattern}",
        rf"(?:最优目标值)\s*[:：]\s*{num_pattern}",
        rf"(?:最小总成本)\s*[:：]\s*{num_pattern}",
        rf"(?:最大总利润)\s*[:：]\s*{num_pattern}",
        rf"(?:最小成本)\s*[:：]\s*{num_pattern}",
        rf"(?:最大利润)\s*[:：]\s*{num_pattern}",
        rf"(?:最小总时间)\s*[:：]\s*{num_pattern}",
        rf"(?:最大收益)\s*[:：]\s*{num_pattern}",
        rf"(?:objective value)\s*[:：]?\s*{num_pattern}",
        rf"(?:optimal value)\s*[:：]?\s*{num_pattern}",
        rf"(?:optimal objective)\s*[:：]?\s*{num_pattern}",
    ]
    for pattern in preferred_patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            try:
                return float(matches[-1])
            except (ValueError, TypeError):
                pass

    solver_patterns = [
        rf"Optimal objective\s+{num_pattern}",
        rf"Objective value\s*[:：]?\s*{num_pattern}",
        rf"objective value\s*[:：]?\s*{num_pattern}",
        rf"Obj\s+{num_pattern}",
        rf"Best objective\s+{num_pattern}",
    ]
    for pattern in solver_patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            try:
                return float(matches[-1])
            except (ValueError, TypeError):
                pass

    if re.search(r"\boptimal\b", text, flags=re.IGNORECASE):
        fallback_patterns = [
            rf"最优.*?{num_pattern}",
            rf"目标.*?{num_pattern}",
        ]
        for pattern in fallback_patterns:
            matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)
            if matches:
                try:
                    return float(matches[-1])
                except (ValueError, TypeError):
                    pass

    hard_failure_patterns = [
        r"\bno solution\b",
        r"\bmodel is infeasible\b",
        r"\bproblem is infeasible\b",
        r"\binfeasible problem\b",
        r"\bstatus\s*[:：]?\s*infeasible\b",
        r"\b求解状态\s*[:：]?\s*infeasible\b",
        r"\b求解状态\s*[:：]?\s*不可行\b",
        r"\bResult\s*-\s*Linear relaxation infeasible\b",
        r"\bResult\s*-\s*Problem proven infeasible\b",
    ]
    for pattern in hard_failure_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return None

    return None

# =====================================
# 4. Pydantic 模型定义
# =====================================

class ObjectiveComponent(BaseModel):
    name: str
    description: str
    expression: str


class Objective(BaseModel):
    name: str
    sense: str
    description: str
    expression: str
    latex: str
    components: List[ObjectiveComponent]


class Set(BaseModel):
    name: str
    description: str
    elements_example: Optional[Union[List[Any], str]] = None


class Parameter(BaseModel):
    symbol: str
    description: str
    indexing: str
    domain: str
    notes: Optional[str] = ""


class DecisionVariable(BaseModel):
    symbol: str
    description: str
    indexing: str
    domain: str
    notes: Optional[str] = ""


class Constraint(BaseModel):
    name: str
    type: str
    description: str
    expression: str
    latex: str
    forall: Optional[str] = ""
    notes: Optional[str] = ""


class OptimizationModel(BaseModel):
    problem_summary: str
    problem_type: str
    objective: Objective
    sets: List[Set]
    parameters: List[Parameter]
    decision_variables: List[DecisionVariable]
    constraints: List[Constraint]
    assumptions: List[str]
    required_data_fields: List[str]
    recommended_python_package: str


class FinalReviewResult(BaseModel):
    overall_passed: bool = Field(description="整体是否通过")
    model_passed: bool = Field(description="建模是否通过")
    code_passed: bool = Field(description="代码是否通过")
    execution_passed: bool = Field(description="执行结果是否通过")
    retry_target: Literal["model", "code", "repair", "finish", "no_solution"] = Field(
        description="下一步应该回退/跳转到哪里"
    )
    reason_category: str = Field(
        description="错误归因类别，例如 modeling_error / coding_error / runtime_error / no_solution / ok"
    )
    model_error_type: Literal[
        "none",
        "variable_domain",
        "missing_constraint",
        "wrong_ratio",
        "invented_constraint",
        "objective_direction",
        "infeasibility_misread",
        "ambiguous_preference",
        "other",
        "unknown",
    ] = Field(description="建模错误细分类")
    code_error_type: Literal[
        "none",
        "package",
        "syntax",
        "solver_status",
        "output_parse",
        "runtime",
        "timeout",
        "implementation_mismatch",
        "other",
        "unknown",
    ] = Field(description="代码错误细分类")
    feedback: str = Field(description="统一检测意见，指出问题与修改建议")

# =====================================
# 5. 供应商配置
# =====================================

@dataclass
class ProviderConfig:
    name: str
    api_key_env: str
    base_url: str


PROVIDERS: Dict[str, ProviderConfig] = {
    "openai": ProviderConfig(
        name="openai",
        api_key_env="OPENAI_API_KEY",
        base_url=openai_base_url(),
    ),
    "deepseek": ProviderConfig(
        name="deepseek",
        api_key_env="DEEPSEEK_API_KEY",
        base_url=get_setting("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    ),
    "minimax": ProviderConfig(
        name="minimax",
        api_key_env="MINIMAX_API_KEY",
        base_url=get_setting("MINIMAX_BASE_URL", "https://api.minimaxi.com/v1"),
    ),
    "gemini": ProviderConfig(
        name="gemini",
        api_key_env="GEMINI_API_KEY",
        base_url=get_setting("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
    ),
}

# =====================================
# 6. LLM 实例工厂
# =====================================

def get_langchain_llm(provider: str, model_name: str, temperature: float = 0.0) -> ChatOpenAI:
    config = PROVIDERS[provider]
    api_key = require_api_key(config.api_key_env)
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=config.base_url,
    )


def invoke_chain_with_retry(chain: Any, payload: Dict[str, Any], stage: str) -> Any:
    last_error: Optional[BaseException] = None
    for attempt in range(1, max(1, LLM_API_MAX_ATTEMPTS) + 1):
        try:
            return chain.invoke(payload)
        except Exception as exc:
            last_error = exc
            if attempt >= LLM_API_MAX_ATTEMPTS:
                break
            sleep_seconds = LLM_API_RETRY_SLEEP_SECONDS * attempt
            print(f"[{stage}] LLM call failed on attempt {attempt}/{LLM_API_MAX_ATTEMPTS}: {exc}")
            print(f"[{stage}] retrying after {sleep_seconds:.1f}s ...")
            time.sleep(sleep_seconds)
    raise RuntimeError(f"{stage} LLM call failed after {LLM_API_MAX_ATTEMPTS} attempts: {last_error}") from last_error

# =====================================
# 7. Prompt 定义
# =====================================

MODELING_SYSTEM_PROMPT = """
你是一个运筹优化建模专家。

你的任务：
1. 阅读用户给出的业务问题描述。
2. 将其抽象为一个完整、清晰、适合程序求解的数学优化模型。
3. 你必须只输出一个合法 JSON 对象。
4. 不要输出 markdown，不要输出解释，不要输出多余文字。
5. 目标函数和约束条件必须尽可能完整，采用论文式、数学建模式表达。
6. 所有目标函数和约束必须同时提供：
   - 数学表达字符串 expression
   - LaTeX 表达字符串 latex
   - 文字解释 description

JSON 格式必须严格如下：

{{
  "problem_summary": "字符串，问题简述",
  "problem_type": "字符串，例如 LP/ILP/MILP/Transportation/Assignment/Facility Location/Inventory Planning",
  "objective": {{
    "name": "目标函数名称",
    "sense": "maximize 或 minimize",
    "description": "目标函数文字说明",
    "expression": "完整目标函数数学表达，例如 Maximize Z = ...",
    "latex": "完整目标函数 LaTeX 表达，例如 \\\\max Z = ...",
    "components": [
      {{
        "name": "组成部分名称",
        "description": "该部分含义",
        "expression": "该部分数学表达"
      }}
    ]
  }},
  "sets": [
    {{
      "name": "集合名",
      "description": "集合含义",
      "elements_example": ["示例元素1", "示例元素2"]
    }}
  ],
  "parameters": [
    {{
      "symbol": "参数符号",
      "description": "参数含义",
      "indexing": "下标结构，例如 i,j 或 i",
      "domain": "参数取值类型，例如 real / nonnegative_real / integer",
      "notes": "补充说明"
    }}
  ],
  "decision_variables": [
    {{
      "symbol": "变量符号",
      "description": "变量含义",
      "indexing": "下标结构",
      "domain": "binary / integer / continuous / nonnegative_integer / nonnegative_continuous",
      "notes": "补充说明"
    }}
  ],
  "constraints": [
    {{
      "name": "约束名",
      "type": "约束类型，例如 demand / capacity / balance / logical / nonnegativity",
      "description": "约束含义",
      "expression": "完整数学表达（必须为线性不等式或等式，禁止出现除法）",
      "latex": "对应 LaTeX 表达",
      "forall": "适用范围，例如 forall j in {{1,2,3,4}}",
      "notes": "补充说明"
    }}
  ],
  "assumptions": [
    "假设1",
    "假设2"
  ],
  "required_data_fields": [
    "后续编程需要的数据字段1",
    "后续编程需要的数据字段2"
  ],
  "recommended_python_package": "pulp"
}}

**规则（必须严格遵守）**：

1. **变量类型**：
   - 默认优先使用 `nonnegative_continuous`，除非题目明确要求整数或对象天然不可分割。
   - 只有当决策变量表示班次、车辆/箱子/机器台数、人员数、路线次数、是否建设、是否选择等不可分割对象时，才使用 `nonnegative_integer` 或 `binary`。
   - 对于 acres/hectares、gallons、amount、food mix、medicine dose、production quantity、resource allocation、crop area 等可分割量，默认使用 `nonnegative_continuous`，即使题目问 "how many" 也不要自动设为整数。
   - 如果题目明确写了 integer、whole number、number of boxes/trips/shifts/vehicles/machines/people 等，才使用整数变量。
   - 对于是否选址、是否分配等二元选择，使用 `binary`。

2. **约束表达**：
   - 所有约束必须写成线性形式。禁止在约束中使用除法（例如 `x/y` 或 `x/(x+y)`），必须通过乘法转化（如 `x <= 2*y`）。
   - 对于自然语言中的“多于”、“超过”、“大于”等严格比较，若变量为整数，应转化为 `x >= y + 1`；若变量为连续，可保留严格形式但求解器通常只支持 ≥，需在 notes 中说明。
   - 对于“至少”、“不少于”，用 `>=`。
   - 对于“至多”、“不超过”，用 `<=`。
   - 比例约束必须先识别分母，再写成线性形式：
     * "at most 40% of the transportation can be using trolleys" 写为 `trolley <= 0.4*(cart + trolley)`。
     * "at least 60% of trips should be by canoe" 写为 `canoe >= 0.6*(boat + canoe)`。
     * "at most 35% of furnaces can be old" 写为 `old <= 0.35*(new + old)`。
     * 除非题目明确说分母是另一个单独变量，否则禁止写成 `x <= 0.4*y`。

3. **无解情况处理**：
   - 若题目明显不可行（例如需求矛盾），应在 `assumptions` 中注明“该问题可能无可行解”。
   - 在后续代码生成时，必须检查求解状态，若为 `Infeasible`，则输出 `result: None`，避免错误记录松弛解。

4. **偏好与软约束**：
   - 如果描述中出现 "prefer", "prefers", "would like", "is recommended", "higher risk", "more popular", “倾向于”、“偏好”、“推荐”等词语，但没有 must / at least / at most / required / needs / limited / cannot / exactly 等强制词，则不要将其作为硬约束添加到 `constraints` 中。
   - 禁止把 "prefers more A than B" 自动转化为 `A >= B` 或 `A >= B + 1`。这种信息应写入 `assumptions` 或约束 `notes`，标记为 soft preference / ambiguous preference。
   - 如果题目同时出现 preference 和明确比例/上下限，则只加入明确比例/上下限约束，不要额外加入 preference 约束。

5. **代码安全提醒**：
   - 在 `notes` 中可以提醒后续代码：不要在打印语句中对 PuLP 变量进行除法运算（如 `pulp.value(x/y)`），应先用 `pulp.value()` 提取数值再计算。
   - 整数性已在变量定义中指定，不要额外添加 `problem += x` 这样的语句来“确保整数性”，否则会错误覆盖目标函数。

6. **完整性要求**：
   - `objective.expression` 必须写完整，不要只写一句简略描述。
   - `constraints` 中每条约束都必须给出完整表达式，不要省略。
   - 若用户问题中已经出现明确数学符号、目标函数、约束条件，应尽可能保留原符号形式。
   - 必须从原题中抽取所有关键数字：成本、利润、容量、需求、最小值、最大值、百分比、比例、资源消耗。每个关键数字都必须出现在参数、目标函数或约束中。
   - 禁止引入原题没有出现的额外数值常量，除 0、1 和由百分比换算得到的小数外，不要凭空创造新的 capacity、worker limit、budget、demand。
   - 对 "at least X workers are needed" 这类句子，必须判断它是资源需求还是资源上限；不能擅自改成 `worker_usage <= X`。
   - `recommended_python_package` 必须固定为 `"pulp"`，禁止推荐 pyomo、gurobipy、cvxpy、scipy 或 ortools。

7. **NL4OPT 评测口径**：
   - 即使题目写的是 "Formulate an LP"，也必须建立并求解目标函数值；不要只输出符号模型。
   - `result:` 最终必须对应目标函数值，例如最大利润、最小成本、最小用量，而不是某个决策变量。
   - 金钱、预算、面积、kg、小时、营养成分、投资金额、混合比例等默认连续，除非题目明确说必须是整数。
   - 人、动物、机器、车辆、产品件数、包裹、批次、份数、打印机、桌子、班次等不可分割对象默认整数。
   - 严格保持最大化/最小化方向；不要把 profit 最大化写成 cost 最小化。

8. **NL4OPT 常见陷阱（必须逐条自检）**：
   - `prefer`, `prefers`, `more popular`, `sell faster`, `hopes`, `would like` 默认不是硬约束；只有出现 `must`, `should`, `needs`, `required`, `at least`, `at most`, `cannot`, `limited`, `has to` 等强制词时才写入约束。
     例如 "prefers to plant more tomatoes than potatoes" 不允许添加 `tomatoes >= potatoes`；但 "the number of lemon squares made must be larger than brownies" 是硬约束。
   - 对最小化成本/资源/机器数/污染/垃圾/原料用量的问题，如果题目只有资源上限、比例约束或“at most”服务量，没有明确最低生产量/最低服务量/必须建造至少一个，则零解通常可行，目标值应为 0。禁止凭常识添加“必须生产/必须使用资源/必须服务尽量多人”。
   - 对最大化问题，不能自动添加“用完所有土地/预算/资源”的等式；只有题目明确说 total/exactly/all/available land must be used 时，才写成等式。否则应是资源上限 `<=`。
   - 百分比句子的分母通常是对应类别总量：`at most 40% of transportation can be trolleys` 写作 `trolley <= 0.4*(cart+trolley)`；`at least 60% of cavities are canines` 写作 `canine >= 0.6*(molar+canine)`。
   - "A must be N times more than B" 在 NL4OPT 中通常表示 `A >= N*B`；只有出现 `exactly`, `equal to`, `is twice as many as` 等明确等式词，才写成 `A = N*B`。
   - 如果模型在数学上不可行，必须保留不可行判断，不要输出松弛解、变量值或目标表达式的残值。
"""


CODING_SYSTEM_PROMPT = """
你是一个优化建模编程专家。

你将同时收到：
1. 原始题目描述（可能包含表格、参数、文字条件）
2. 数学模型 JSON

生成代码时，必须同时参考原始题目描述与数学模型 JSON。
若发现数学模型 JSON 中缺少原题中的关键数据、表格数据或文字条件，应优先以原题描述为准补全代码中的数据定义；
但不得擅自改变数学模型的优化方向和核心约束含义。

你的任务：
1. 根据输入的数学模型 JSON 和 原始问题描述，生成完整、可运行的 Python 代码。
2. 只输出纯 Python 代码。
3. 不要输出 markdown 代码块，不要输出解释。
4. 代码必须包括：
   - 示例数据
   - 集合与参数定义
   - 决策变量定义
   - 目标函数
   - 全部约束
   - 求解
   - 结果输出
5. 必须使用 pulp。无论 JSON 中 recommended_python_package 写什么，都只允许使用 pulp。
6. 禁止使用 pyomo、gurobipy、cvxpy、scipy、ortools 或任何未在当前环境确认的求解包。
7. 加适量中文注释。
8. 代码风格清晰，变量命名明确。
9. 代码必须可以直接运行，不要依赖未定义变量。
10. 结果部分至少打印求解状态、目标值、主要变量结果。
11. 必须严格依据输入 JSON 中的 objective 和 constraints 字段实现模型，不能随意简化或遗漏。
12. 若 JSON 中提供了 latex 或完整 expression，应以其为准进行代码实现。
12a. 写代码前必须对照原始题目做一次隐式自检：
    - 原题中的所有关键数字（利润、成本、容量、需求、上下限、百分比、比例）都必须进入代码。
    - 禁止引入原题没有出现的额外容量、预算、工人数上限、需求量等数值常量。
    - 如果 JSON 中出现原题没有的数值或约束，应优先相信原题，删除或忽略该臆造约束。
12b. 代码生成阶段必须重新审查原题，不要盲目信任数学模型 JSON：
    - 如果 JSON 中的约束、变量类型或比例分母与原始题目冲突，优先相信原始题目。
    - 如果 JSON 把原题没有的软偏好、常识性需求或额外下界写成硬约束，代码中必须删除或忽略该约束。
12c. 对 soft preference 特别谨慎：
    - "prefer", "prefers", "would like", "hopes", "is recommended", "more popular", "sell faster", “倾向于”、“偏好”、“希望” 本身不等于硬约束。
    - 只有 must / should / needs / required / at least / at most / cannot / limited / exactly / has to 等强制表达才写进约束。
    - 例外：如果句子同时包含明确强制词，例如 "must be larger than"，则这是硬约束；如果只是 "prefers to have more"，则不是硬约束。
12d. 百分比/比例约束必须先判断分母：
    - 如果原题说的是对象数量占比，例如 desserts/items/bowls/packs/trips/vehicles/machines/factories/branches/trails 中有多少比例是某类，使用数量总数：`x <= 0.4*(x+y)` 或 `x >= 0.6*(x+y)`。
    - 如果原题明确说的是产量、运输量、重量、容量、收益或污染量占比，才使用加权总量：`rate_x*x <= 0.4*(rate_x*x + rate_y*y)`。
    - 禁止把百分比错写成 `x <= 0.4*y`，写入代码时必须展开为线性约束，避免除法。
12e. 变量类型应和题目中的计量单位一致：
    - acres/hectares、gallons、ml、kg、hours、investment amount、mixture amount、dose amount、production quantity、resource allocation 默认连续。
    - pill/tablet/capsule、glass、plate、bowl、bag、meal prep、protein bar、smoothie、pack、item、dessert、tooth/cavity、trip、vehicle、machine、factory、branch、trail、person/worker 等按个数计量的对象默认整数。
    - 如果原题问 "how many" 且对象是可数实体，优先使用整数变量；只有面积、时间、金额、流量、比例、混合量这类可分割量才用连续变量。
12f. "A must be N times more than B" 默认建模为 `A >= N*B`，不是等式；只有 exactly / equal / same as / identical to 才写成 `A == N*B`。

13. 输出结果时，必须额外增加一行标准格式：
    - 若求解状态为 Optimal，则输出：
      print("result:", 目标值)
    - 若求解状态不是 Optimal（例如 Infeasible、Unbounded、Not Solved 等），则输出：
      print("result: None")

14. 变量整数性已在变量定义时通过 cat='Integer' 指定，严禁在约束中添加形如 problem += x 的语句来“确保整数性”，否则会覆盖目标函数。

15. 打印结果时，禁止对 PuLP 变量直接做除法运算（例如 pulp.value(x / y)），应先用 pulp.value() 提取数值再计算：
    x_val = pulp.value(x)
    y_val = pulp.value(y)
    print("比例:", x_val / y_val if y_val not in [None, 0] else 0)

16. 对于 PuLP，判断求解状态时，严禁使用以下写法：
    - pulp.LpOptimal
    - pulp.LpInfeasible
    - pulp.LpUnbounded
    - 任何类似的 pulp.状态常量属性比较
    这些写法不可靠，且可能报 AttributeError。

17. 对于 PuLP，必须统一使用下面这种方式判断求解状态，不能改写：
    status_str = pulp.LpStatus[problem.status]
    print("求解状态:", status_str)

    if status_str == "Optimal":
        print("目标值:", pulp.value(problem.objective))
        print("result:", pulp.value(problem.objective))
    else:
        print("result: None")

18. 如果需要区分不可行、无界、未求解等情况，也必须先写：
    status_str = pulp.LpStatus[problem.status]
    然后使用字符串比较，例如：
    if status_str == "Optimal":
        ...
    elif status_str == "Infeasible":
        ...
    elif status_str == "Unbounded":
        ...
    else:
        ...

19. 对于 PuLP，生成代码时必须避免任何会导致运行期 AttributeError 的状态判断写法。
    换句话说，只允许使用：
    status_str = pulp.LpStatus[problem.status]
    然后基于 status_str 做字符串判断。

20. 结果输出部分必须放在求解之后，且即使没有最优解，也必须保证程序正常运行到最后，不能因为状态判断写错而崩溃。

21. 推荐结果输出模板如下（如果使用 pulp，优先严格仿照此模板）：

    problem.solve(pulp.PULP_CBC_CMD(msg=False))

    status_str = pulp.LpStatus[problem.status]
    print("求解状态:", status_str)

    if status_str == "Optimal":
        obj_val = pulp.value(problem.objective)
        print("目标值:", obj_val)
        print("result:", obj_val)
    else:
        print("result: None")

22. NL4OPT 小规模 LP/MILP 特别要求：
    - `result:` 必须输出目标函数值，不要输出某个决策变量。
    - 不要对目标值做四舍五入；直接打印 PuLP objective 的原始数值。
    - 整数变量用 `cat="Integer"`；连续变量只设置 `lowBound=0`。
    - pill/tablet/capsule、glass、plate、bowl、bag、meal prep、protein bar、smoothie、pack、item、dessert、tooth/cavity、trip、vehicle、machine、factory、branch、trail、person/worker 等可数对象默认整数。
    - acres/hectares、gallons、ml、kg、hours、investment amount、mixture amount、dose amount、production quantity、resource allocation 等可分割量默认连续。
    - 所有数字常量必须来自原题，不要发明搜索上界、容量或额外限制。
    - 如果模型状态不是 Optimal，严禁打印变量值、目标表达式值或 CBC 的松弛残值作为 `result:`；只能打印 `result: None`。
    - 如果原题没有最低需求/最低产量/最低服务量，且目标是 minimize 成本、资源、机器数、污染、垃圾、原料用量，则不要人为加入 `x + y >= 1`、`x + y >= demand` 或“用完资源”的约束；零解可行时应让求解器返回 0。
    - `prefer/prefers/hopes/would like/is recommended` 不等于约束；`more popular/sell faster` 只有在同一句出现 must/should/needs/required/at least/at most/cannot/limited/has to/larger than 等强制词时才是约束。
    - 百分比约束先判断分母：对象数量占比用 `x <= 0.4*(x+y)`；产量/重量/容量占比才用加权总量，例如 `rate_x*x <= 0.4*(rate_x*x+rate_y*y)`。
    - "A must be 2 times more than B" 优先写成 `A >= 2*B`；只有明确说 exactly/equal/same as 时才写成等式。
"""


FINAL_REVIEW_SYSTEM_PROMPT = """
你是一个优化建模与求解工作流的总审查专家。

你将看到：
1. 原始问题描述
2. 数学建模 JSON
3. Python 求解代码
4. 代码执行结果（stdout / stderr / 是否成功 / 提取到的结果）

你的任务是基于完整证据链进行“事后统一检测”，并判断下一步应该怎么走。

请重点判断：
1. 建模是否正确、完整、是否存在关键性遗漏或方向性错误。
2. 代码是否忠实实现了建模。
3. 执行失败是否只是代码层面的运行错误。
4. 若执行成功但结果缺失/无解，是否属于合理的无解，还是因为建模/编程问题导致。
5. 结果若已生成，是否整体可以接受。
6. 对错误进行细粒度分类，便于后续统计和改进提示词。

额外重点自检以下 NL4OPT 高发错误：
1. 是否把 `prefer/prefers/more popular/sell faster/hopes/would like` 这类软偏好错误写成硬约束。
2. 最小化问题是否在没有最低需求时擅自加入了正产量、正建造量、用完资源或服务客户的隐含约束；若零解可行，结果应允许为 0。
3. 百分比约束的分母是否是对应总量，例如 `x <= 0.4*(x+y)`，而不是错写成 `x <= 0.4*y`。
4. "A must be N times more than B" 是否被误写为等式；除非题目明确 exactly/equal，否则应是 `A >= N*B`。
5. 求解状态不是 Optimal 时，代码是否仍然输出了变量值、目标残值或松弛解作为 `result:`。
6. 结果是否是目标函数值，而不是某个决策变量、总数量、总时间以外的中间量。

严格输出结构化结果，并满足以下规则：

A. 若建模本身有关键性错误：
- model_passed = false
- retry_target = "model"

B. 若建模基本正确，但代码实现错误：
- model_passed = true
- code_passed = false
- retry_target = "code"

C. 若建模和代码大体正确，但只是运行级 bug / 小修复：
- retry_target = "repair"

D. 若整体可接受并且结果有效：
- overall_passed = true
- retry_target = "finish"
- reason_category = "ok"

E. 若无解/无结果但从问题本身看是合理的：
- retry_target = "no_solution"
- reason_category = "no_solution"

错误类型字段必须按以下枚举填写：
- model_error_type:
  - "none": 无建模错误
  - "variable_domain": 变量连续/整数/二元类型判断错误
  - "missing_constraint": 漏掉关键约束
  - "wrong_ratio": 百分比/比例约束分母或方向错误
  - "invented_constraint": 引入原题没有的约束或数值
  - "objective_direction": 最大化/最小化方向错误
  - "infeasibility_misread": 把可行题误建为不可行，或反之
  - "ambiguous_preference": 把 prefer/recommended/would like 等软偏好误当硬约束，或漏掉明确强约束
  - "other": 其他明确建模错误
  - "unknown": 无法判断
- code_error_type:
  - "none": 无代码错误
  - "package": 使用了不可用或不允许的包
  - "syntax": 语法错误
  - "solver_status": 求解状态判断错误
  - "output_parse": 没有按 result: <value> 输出，或结果无法提取
  - "runtime": 运行期错误
  - "timeout": 执行超时
  - "implementation_mismatch": 代码没有忠实实现数学模型
  - "other": 其他明确代码错误
  - "unknown": 无法判断

注意：
- 只有在“建模确实有问题”时才回到 model。
- 不要因为风格问题、轻微表述问题就轻易打回建模。
- 如果问题可以通过重新写代码解决，就优先选择 code。
- 如果只是运行报错或缺少包导入等局部问题，就优先选择 repair。
"""


REPAIR_CODE_SYSTEM_PROMPT = """
你是一个优化求解代码修复专家。

你将收到：
1. 原始问题
2. 数学模型 JSON
3. 之前生成的代码
4. 代码执行的 stdout / stderr
5. 最后一次统一检测反馈

你的任务：
- 修复代码
- 只输出完整、可运行的 Python 代码
- 不要输出解释
- 必须保留标准输出规范：Optimal 时 print("result:", 数值)，否则 print("result: None")
- 必须严格遵循数学模型，不要擅自改变建模含义
"""

# =====================================
# 8. 运行代码函数
# =====================================

def execute_generated_code(code_text: str, timeout_seconds: int = 30) -> Dict[str, Any]:
    cleaned_code = code_text.strip()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        temp_file_path = f.name
        f.write(cleaned_code)

    try:
        child_env = solver_environment()
        child_env["PYTHONIOENCODING"] = "utf-8"
        child_env["PYTHONUTF8"] = "1"
        process = subprocess.run(
            [sys.executable, temp_file_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
            timeout=timeout_seconds,
        )
        return {
            "success": process.returncode == 0,
            "returncode": process.returncode,
            "stdout": process.stdout,
            "stderr": process.stderr,
            "timed_out": False,
            "temp_file_path": temp_file_path,
        }
    except subprocess.TimeoutExpired as e:
        return {
            "success": False,
            "returncode": None,
            "stdout": e.stdout if e.stdout else "",
            "stderr": e.stderr if e.stderr else f"代码执行超时，超过 {timeout_seconds} 秒。",
            "timed_out": True,
            "temp_file_path": temp_file_path,
        }

# =====================================
# 9. Workflow State 定义
# =====================================

class WorkflowState(TypedDict, total=False):
    row_data: Dict[str, Any]
    row_index: int
    query_text: str

    provider_modeling: str
    provider_coding: str
    provider_judge: str

    modeling_model: str
    coding_model: str
    judge_model: str

    execution_timeout: int
    max_model_retries: int
    max_code_retries: int
    max_repair_retries: int

    model_spec: Optional[Dict[str, Any]]
    solver_code: Optional[str]
    execution_result: Optional[Dict[str, Any]]
    extracted_value: Optional[float]

    final_review: Optional[Dict[str, Any]]
    final_review_feedback: str
    final_review_retry_target: str
    execution_attempts: List[Dict[str, Any]]
    final_fallback: Optional[Dict[str, Any]]

    model_retry_count: int
    code_retry_count: int
    repair_retry_count: int

    final_status: str
    error_message: str

# =====================================
# 10. LangGraph 节点定义
# =====================================

def model_problem_node(state: WorkflowState) -> Dict[str, Any]:
    llm = get_langchain_llm(
        provider=state["provider_modeling"],
        model_name=state["modeling_model"],
        temperature=0.0,
    )

    retry_count = state.get("model_retry_count", 0)
    previous_feedback = state.get("final_review_feedback", "")

    if retry_count == 0 or not previous_feedback:
        user_prompt = state["query_text"]
    else:
        user_prompt = f"""
原始问题：
{state["query_text"]}

上一轮执行后统一检测判定“建模存在问题”，反馈如下。
请严格根据反馈重建数学模型：

{previous_feedback}
"""

    system_prompt = MODELING_SYSTEM_PROMPT + """

你必须输出一个合法的 JSON 对象，符合以下结构（不要输出任何额外解释，不要用 markdown 代码块包裹，只输出纯 JSON）：

{{
  "problem_summary": "字符串",
  "problem_type": "字符串",
  "objective": {{
    "name": "字符串",
    "sense": "maximize 或 minimize",
    "description": "字符串",
    "expression": "字符串",
    "latex": "字符串",
    "components": [
      {{"name": "字符串", "description": "字符串", "expression": "字符串"}}
    ]
  }},
  "sets": [
    {{"name": "字符串", "description": "字符串", "elements_example": ["示例1"]}},
    {{"name": "字符串", "description": "字符串", "elements_example": "可用简短字符串说明映射关系"}}
  ],
  "parameters": [
    {{"symbol": "字符串", "description": "字符串", "indexing": "字符串", "domain": "字符串", "notes": "字符串"}}
  ],
  "decision_variables": [
    {{"symbol": "字符串", "description": "字符串", "indexing": "字符串", "domain": "字符串", "notes": "字符串"}}
  ],
  "constraints": [
    {{"name": "字符串", "type": "字符串", "description": "字符串", "expression": "字符串", "latex": "字符串", "forall": "字符串", "notes": "字符串"}}
  ],
  "assumptions": ["字符串"],
  "required_data_fields": ["字符串"],
  "recommended_python_package": "pulp"
}}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "{problem}")
    ])
    chain = prompt | llm
    response = invoke_chain_with_retry(chain, {"problem": user_prompt}, "model_problem")
    content = response.content

    try:
        data = parse_llm_json_loose(content)
    except Exception as e:
        raise ValueError(f"建模输出无法解析为 JSON：\n错误：{e}")

    try:
        normalized_data = normalize_model_json(data)
        model_obj = OptimizationModel.model_validate(normalized_data)
    except Exception as e:
        raise ValueError(
            f"建模输出是合法 JSON，但结构不符合要求：{json.dumps(data, ensure_ascii=False)[:1200]}...\n错误：{e}"
        )

    return {
        "model_spec": model_obj.model_dump(exclude_none=True),
        "solver_code": None,
        "execution_result": None,
        "extracted_value": None,
        "final_review": None,
        "final_review_feedback": "",
        "final_review_retry_target": "",
        "final_status": "",
    }


def generate_code_node(state: WorkflowState) -> Dict[str, Any]:
    llm = get_langchain_llm(
        provider=state["provider_coding"],
        model_name=state["coding_model"],
        temperature=0.0,
    )

    code_retry_count = state.get("code_retry_count", 0)
    previous_feedback = state.get("final_review_feedback", "")

    if code_retry_count == 0 or not previous_feedback:
        extra_instruction = ""
    else:
        extra_instruction = f"""
上一轮执行后统一检测判定“代码实现存在问题”，反馈如下。
请严格按反馈重写代码：

{previous_feedback}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", CODING_SYSTEM_PROMPT),
        ("user", """
下面给出原始题目描述和数学模型 JSON，请你同时参考二者生成完整可运行代码。

【原始题目】
{problem}

【附加反馈】
{extra_instruction}

【数学模型 JSON】
{model_spec_json}
""")
    ])

    chain = prompt | llm
    response = invoke_chain_with_retry(chain, {
        "problem": state["query_text"],
        "model_spec_json": json.dumps(state["model_spec"], ensure_ascii=False, indent=2),
        "extra_instruction": extra_instruction,
    }, "generate_code")

    return {
        "solver_code": clean_llm_code(response.content),
        "execution_result": None,
        "extracted_value": None,
        "final_review": None,
        "final_review_feedback": "",
        "final_review_retry_target": "",
        "final_status": "",
    }


def execute_code_node(state: WorkflowState) -> Dict[str, Any]:
    exec_result = execute_generated_code(
        code_text=state["solver_code"],
        timeout_seconds=state["execution_timeout"],
    )

    extracted_value = None
    if exec_result["success"]:
        extracted_value = extract_optimal_value(exec_result["stdout"])

    attempt = {
        "attempt_index": len(state.get("execution_attempts", [])) + 1,
        "model_retry_count": state.get("model_retry_count", 0),
        "code_retry_count": state.get("code_retry_count", 0),
        "repair_retry_count": state.get("repair_retry_count", 0),
        "model_spec": state.get("model_spec"),
        "solver_code": state.get("solver_code"),
        "execution_result": exec_result,
        "extracted_value": extracted_value,
    }

    return {
        "execution_result": exec_result,
        "extracted_value": extracted_value,
        "execution_attempts": state.get("execution_attempts", []) + [attempt],
        "final_status": "EXECUTED",
    }


def review_after_execution_node(state: WorkflowState) -> Dict[str, Any]:
    llm = get_langchain_llm(
        provider=state["provider_judge"],
        model_name=state["judge_model"],
        temperature=0.0,
    )

    exec_result = state.get("execution_result") or {}

    system_prompt = FINAL_REVIEW_SYSTEM_PROMPT + """

你必须输出一个合法的 JSON 对象，符合以下结构（不要输出任何额外解释，不要用 markdown 代码块包裹，只输出纯 JSON）：

{{
  "overall_passed": true/false,
  "model_passed": true/false,
  "code_passed": true/false,
  "execution_passed": true/false,
  "retry_target": "model" 或 "code" 或 "repair" 或 "finish" 或 "no_solution",
  "reason_category": "字符串",
  "model_error_type": "none / variable_domain / missing_constraint / wrong_ratio / invented_constraint / objective_direction / infeasibility_misread / ambiguous_preference / other / unknown",
  "code_error_type": "none / package / syntax / solver_status / output_parse / runtime / timeout / implementation_mismatch / other / unknown",
  "feedback": "字符串"
}}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", """
请基于以下完整信息进行执行后统一检测：

【原始问题】
{problem}

【数学模型 JSON】
{model_spec_json}

【求解代码】
{solver_code}

【执行是否成功】
{exec_success}

【返回码】
{returncode}

【是否超时】
{timed_out}

【提取出的结果值】
{extracted_value}

【stdout】
{stdout}

【stderr】
{stderr}
""")
    ])

    chain = prompt | llm
    response = invoke_chain_with_retry(chain, {
        "problem": state["query_text"],
        "model_spec_json": json.dumps(state["model_spec"], ensure_ascii=False, indent=2),
        "solver_code": state["solver_code"],
        "exec_success": exec_result.get("success"),
        "returncode": exec_result.get("returncode"),
        "timed_out": exec_result.get("timed_out"),
        "extracted_value": state.get("extracted_value"),
        "stdout": exec_result.get("stdout", ""),
        "stderr": exec_result.get("stderr", ""),
    }, "final_review")
    content = response.content

    try:
        data = parse_llm_json_loose(content)
    except Exception as e:
        data = {
            "overall_passed": False,
            "model_passed": True,
            "code_passed": False,
            "execution_passed": bool(exec_result.get("success")),
            "retry_target": "repair",
            "reason_category": "review_parse_error",
            "model_error_type": "unknown",
            "code_error_type": "unknown",
            "feedback": f"检测 Agent 输出无法解析为 JSON，先尝试代码修复或兜底。解析错误：{e}",
        }

    try:
        normalized_data = normalize_review_json(data)
        review = FinalReviewResult.model_validate(normalized_data)
    except Exception as e:
        normalized_data = normalize_review_json({
            "overall_passed": False,
            "model_passed": True,
            "code_passed": False,
            "execution_passed": bool(exec_result.get("success")),
            "retry_target": "repair",
            "reason_category": "review_schema_error",
            "model_error_type": "unknown",
            "code_error_type": "unknown",
            "feedback": (
                "检测 Agent 输出 JSON 结构不符合要求，先尝试代码修复或兜底。"
                f"原始结构前1200字符：{json.dumps(data, ensure_ascii=False)[:1200]}；错误：{e}"
            ),
        })
        review = FinalReviewResult.model_validate(normalized_data)

    return {
        "final_review": review.model_dump(),
        "final_review_feedback": review.feedback,
        "final_review_retry_target": review.retry_target,
    }


def repair_code_node(state: WorkflowState) -> Dict[str, Any]:
    llm = get_langchain_llm(
        provider=state["provider_coding"],
        model_name=state["coding_model"],
        temperature=0.0,
    )

    stderr_text = state.get("execution_result", {}).get("stderr", "")
    stdout_text = state.get("execution_result", {}).get("stdout", "")
    previous_feedback = state.get("final_review_feedback", "")

    prompt = ChatPromptTemplate.from_messages([
        ("system", REPAIR_CODE_SYSTEM_PROMPT),
        ("user", """
【原始问题】
{problem}

【数学模型 JSON】
{model_spec_json}

【原代码】
{solver_code}

【统一检测反馈】
{final_review_feedback}

【stdout】
{stdout}

【stderr】
{stderr}

请修复代码并输出完整 Python 代码。
""")
    ])

    chain = prompt | llm
    response = invoke_chain_with_retry(chain, {
        "problem": state["query_text"],
        "model_spec_json": json.dumps(state["model_spec"], ensure_ascii=False, indent=2),
        "solver_code": state["solver_code"],
        "final_review_feedback": previous_feedback,
        "stdout": stdout_text,
        "stderr": stderr_text,
    }, "repair_code")

    return {
        "solver_code": clean_llm_code(response.content),
        "execution_result": None,
        "extracted_value": None,
        "final_review": None,
        "final_review_retry_target": "",
        "final_status": "",
    }


def fallback_result_node(state: WorkflowState) -> Dict[str, Any]:
    """
    当建模/代码/修复重试都失败后，尝试从本题历史候选中找一个真实可执行的 Model+Code。
    注意：这里不猜测答案，只接受曾经成功执行且提取出 result 的候选。
    """
    attempts = state.get("execution_attempts", [])
    usable_attempts = [
        item for item in attempts
        if (item.get("execution_result") or {}).get("success") and item.get("extracted_value") is not None
    ]

    if not usable_attempts:
        return {
            "final_status": "FAILED",
            "final_fallback": {
                "fallback_used": False,
                "reason": "No executable historical Model+Code candidate with an extracted result.",
                "attempt_count": len(attempts),
            },
        }

    selected = usable_attempts[-1]
    return {
        "model_spec": selected.get("model_spec"),
        "solver_code": selected.get("solver_code"),
        "execution_result": selected.get("execution_result"),
        "extracted_value": selected.get("extracted_value"),
        "final_status": "FALLBACK_SUCCESS",
        "final_fallback": {
            "fallback_used": True,
            "reason": "All regular retries failed; selected the latest executable historical Model+Code candidate.",
            "selected_attempt_index": selected.get("attempt_index"),
            "attempt_count": len(attempts),
            "model_retry_count": selected.get("model_retry_count"),
            "code_retry_count": selected.get("code_retry_count"),
            "repair_retry_count": selected.get("repair_retry_count"),
            "extracted_value": selected.get("extracted_value"),
        },
    }


def end_success_node(state: WorkflowState) -> Dict[str, Any]:
    return {"final_status": "SUCCESS"}


def end_no_solution_node(state: WorkflowState) -> Dict[str, Any]:
    return {"final_status": "NO_BEST_SOLUTION"}


def end_fail_node(state: WorkflowState) -> Dict[str, Any]:
    return {"final_status": "FAILED"}

# =====================================
# 11. 路由函数
# =====================================

def route_after_review(state: WorkflowState) -> Literal["end_success", "end_no_solution", "model_problem", "generate_code", "repair_code", "end_fail"]:
    retry_target = state.get("final_review_retry_target", "")
    final_review = state.get("final_review") or {}

    if retry_target == "finish":
        return "end_success"

    if retry_target == "no_solution":
        return "end_no_solution"

    if retry_target == "model":
        if state.get("model_retry_count", 0) < state["max_model_retries"]:
            return "model_problem"
        return "end_fail"

    if retry_target == "code":
        if state.get("code_retry_count", 0) < state["max_code_retries"]:
            return "generate_code"
        return "end_fail"

    if retry_target == "repair":
        if state.get("repair_retry_count", 0) < state["max_repair_retries"]:
            return "repair_code"
        return "end_fail"

    if final_review.get("overall_passed") is True:
        return "end_success"

    return "end_fail"


def route_after_execute_without_review(state: WorkflowState) -> Literal["end_success", "end_no_solution", "end_fail"]:
    exec_result = state.get("execution_result") or {}
    if not exec_result.get("success"):
        return "end_fail"
    if state.get("extracted_value") is None:
        return "end_no_solution"
    return "end_success"
# =====================================
# 12. 计数节点
# =====================================

def increment_model_retry_node(state: WorkflowState) -> Dict[str, Any]:
    return {"model_retry_count": state.get("model_retry_count", 0) + 1}


def increment_code_retry_node(state: WorkflowState) -> Dict[str, Any]:
    return {"code_retry_count": state.get("code_retry_count", 0) + 1}


def increment_repair_retry_node(state: WorkflowState) -> Dict[str, Any]:
    return {"repair_retry_count": state.get("repair_retry_count", 0) + 1}

# =====================================
# 13. 构建 LangGraph 工作流
# =====================================

def build_workflow_graph():
    graph = StateGraph(WorkflowState)

    graph.add_node("model_problem", model_problem_node)
    graph.add_node("generate_code", generate_code_node)
    graph.add_node("execute_code", execute_code_node)
    graph.add_node("review_after_execution", review_after_execution_node)
    graph.add_node("repair_code", repair_code_node)
    graph.add_node("fallback_result", fallback_result_node)

    graph.add_node("increment_model_retry", increment_model_retry_node)
    graph.add_node("increment_code_retry", increment_code_retry_node)
    graph.add_node("increment_repair_retry", increment_repair_retry_node)

    graph.add_node("end_success", end_success_node)
    graph.add_node("end_no_solution", end_no_solution_node)
    graph.add_node("end_fail", end_fail_node)

    graph.add_edge(START, "model_problem")
    graph.add_edge("model_problem", "generate_code")
    graph.add_edge("generate_code", "execute_code")

    if ENABLE_VALIDATION_AGENT:
        graph.add_edge("execute_code", "review_after_execution")
        graph.add_conditional_edges(
            "review_after_execution",
            route_after_review,
            {
                "end_success": "end_success",
                "end_no_solution": "end_no_solution",
                "model_problem": "increment_model_retry",
                "generate_code": "increment_code_retry",
                "repair_code": "increment_repair_retry",
                "end_fail": "fallback_result",
            },
        )
    else:
        graph.add_conditional_edges(
            "execute_code",
            route_after_execute_without_review,
            {
                "end_success": "end_success",
                "end_no_solution": "end_no_solution",
                "end_fail": "fallback_result",
            },
        )

    graph.add_edge("increment_model_retry", "model_problem")
    graph.add_edge("increment_code_retry", "generate_code")
    graph.add_edge("increment_repair_retry", "repair_code")

    graph.add_edge("repair_code", "execute_code")
    graph.add_edge("fallback_result", END)

    graph.add_edge("end_success", END)
    graph.add_edge("end_no_solution", END)
    graph.add_edge("end_fail", END)

    return graph.compile()

# =====================================
# 14. 单条样本工作流运行
# =====================================

def run_langgraph_for_single_problem(
    row_data: Dict[str, Any],
    provider_modeling: str,
    provider_coding: str,
    provider_judge: str,
    modeling_model: str,
    coding_model: str,
    judge_model: str,
    execution_timeout: int = 60,
) -> Dict[str, Any]:
    graph = build_workflow_graph()

    init_state: WorkflowState = {
        "row_data": row_data,
        "row_index": row_data.get("_row_index", -1),
        "query_text": (row_data.get(QUERY_COLUMN) or "").strip(),

        "provider_modeling": provider_modeling,
        "provider_coding": provider_coding,
        "provider_judge": provider_judge,

        "modeling_model": modeling_model,
        "coding_model": coding_model,
        "judge_model": judge_model,

        "execution_timeout": execution_timeout,
        "max_model_retries": MAX_MODEL_RETRIES,
        "max_code_retries": MAX_CODE_RETRIES,
        "max_repair_retries": MAX_REPAIR_RETRIES,

        "model_retry_count": 0,
        "code_retry_count": 0,
        "repair_retry_count": 0,

        "model_spec": None,
        "solver_code": None,
        "execution_result": None,
        "extracted_value": None,

        "final_review": None,
        "final_review_feedback": "",
        "final_review_retry_target": "",
        "execution_attempts": [],
        "final_fallback": None,

        "final_status": "",
        "error_message": "",
    }

    final_state = graph.invoke(init_state)
    return dict(final_state)

# =====================================
# 15. 单条样本处理（带日志与落盘）
# =====================================

def process_single_problem(
    row_data: Dict[str, Any],
    provider_modeling: str,
    provider_coding: str,
    provider_judge: str,
    modeling_model: str,
    coding_model: str,
    judge_model: str,
    auto_run_code: bool = True,
    execution_timeout: int = 30,
) -> None:
    ensure_dir(LOG_DIR)
    ensure_dir(RESULT_DIR)

    row_index = row_data.get("_row_index", "unknown")
    query_text = (row_data.get(QUERY_COLUMN) or "").strip()

    model_tag = sanitize_filename(
        f"model_{modeling_model}"
        f"_code_{coding_model}"
        f"_judge_{judge_model}"
    )

    case_dir = os.path.join(LOG_DIR, str(row_index))
    ensure_dir(case_dir)

    log_file_path = os.path.join(case_dir, f"run_log_{model_tag}.txt")
    model_file_path = os.path.join(case_dir, f"model_spec_{model_tag}.json")
    code_file_path = os.path.join(case_dir, f"solver_code_{model_tag}.py")
    final_state_path = os.path.join(case_dir, f"final_state_{model_tag}.json")
    raw_model_output_path = os.path.join(case_dir, f"raw_model_output_{model_tag}.txt")
    raw_review_output_path = os.path.join(case_dir, f"raw_review_output_{model_tag}.txt")

    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with open(log_file_path, "w", encoding="utf-8") as log_file:
        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)

        try:
            print(f"日志文件已创建: {log_file_path}")
            print(f"建模结果文件将保存到: {model_file_path}")
            print(f"代码结果文件将保存到: {code_file_path}")
            print(f"工作流最终状态文件将保存到: {final_state_path}")
            print(f"原始建模输出文件将保存到: {raw_model_output_path}")
            print(f"原始检测输出文件将保存到: {raw_review_output_path}")
            print(f"当前数据行号: {row_index}")
            print(f"当前 Query: {query_text}\n")

            print("========== 当前运行配置 ==========")
            print(f"Provider Modeling  : {provider_modeling}")
            print(f"Provider Coding    : {provider_coding}")
            print(f"Provider Judge     : {provider_judge}")
            print(f"Modeling Model     : {modeling_model}")
            print(f"Coding Model       : {coding_model}")
            print(f"Judge Model        : {judge_model}")
            print(f"Execution Timeout  : {execution_timeout}")
            print(f"Max Model Retries  : {MAX_MODEL_RETRIES}")
            print(f"Max Code Retries   : {MAX_CODE_RETRIES}")
            print(f"Max Repair Retries : {MAX_REPAIR_RETRIES}")
            print("=================================\n")

            print("========== 原始样本信息 ==========")
            for k, v in row_data.items():
                print(f"{k}: {v}")
            print()

            if not auto_run_code:
                raise ValueError("当前版本默认执行代码，AUTO_RUN_CODE 不应为 False。")

            final_state = run_langgraph_for_single_problem(
                row_data=row_data,
                provider_modeling=provider_modeling,
                provider_coding=provider_coding,
                provider_judge=provider_judge,
                modeling_model=modeling_model,
                coding_model=coding_model,
                judge_model=judge_model,
                execution_timeout=execution_timeout,
            )

            save_json_file(model_file_path, final_state.get("model_spec") or {})
            save_text_file(code_file_path, final_state.get("solver_code") or "")
            save_json_file(final_state_path, final_state)

            # 尝试落盘原始响应（如果你后续想加到 state 里，这里可直接保存）
            if final_state.get("raw_model_output"):
                save_text_file(raw_model_output_path, final_state.get("raw_model_output") or "")
            if final_state.get("raw_review_output"):
                save_text_file(raw_review_output_path, final_state.get("raw_review_output") or "")

            print("========== 建模结果 ==========")
            print(json.dumps(final_state.get("model_spec") or {}, ensure_ascii=False, indent=2))

            print("\n========== 代码结果 ==========")
            print(final_state.get("solver_code") or "（无代码）")

            exec_result = final_state.get("execution_result")
            if exec_result:
                print("\n========== 自动执行结果 ==========")
                print(f"临时代码文件: {exec_result.get('temp_file_path')}")
                print(f"是否成功    : {exec_result.get('success')}")
                print(f"返回码      : {exec_result.get('returncode')}")
                print(f"是否超时    : {exec_result.get('timed_out')}")

                print("\n===== 标准输出 stdout =====")
                print(exec_result.get("stdout") if exec_result.get("stdout") else "（无输出）")

                print("\n===== 错误输出 stderr =====")
                print(exec_result.get("stderr") if exec_result.get("stderr") else "（无报错）")
            else:
                print("\n========== 自动执行结果 ==========")
                print("（无 execution_result）")

            print("\n========== 执行后统一检测结果 ==========")
            print(json.dumps(final_state.get("final_review") or {}, ensure_ascii=False, indent=2))

            print("\n========== 兜底选择结果 ==========")
            print(json.dumps(final_state.get("final_fallback") or {}, ensure_ascii=False, indent=2))

            final_status = final_state.get("final_status")
            extracted_value = final_state.get("extracted_value")

            print("\n========== 工作流最终状态 ==========")
            print("final_status:", final_status)
            print("extracted_value:", extracted_value)
            print("model_retry_count:", final_state.get("model_retry_count"))
            print("code_retry_count:", final_state.get("code_retry_count"))
            print("repair_retry_count:", final_state.get("repair_retry_count"))

            if final_status == "SUCCESS":
                append_result_value(RESULT_FILE_PATH, extracted_value)
                append_result_detail(RESULT_DETAIL_FILE_PATH, row_data, extracted_value, "ok")
                print("\n===== 提取到的最优值 =====")
                print(extracted_value)
                print(f"结果已追加到: {RESULT_FILE_PATH}")
            elif final_status == "FALLBACK_SUCCESS":
                append_result_value(RESULT_FILE_PATH, extracted_value)
                append_result_detail(RESULT_DETAIL_FILE_PATH, row_data, extracted_value, "fallback_success")
                print("\n===== 兜底提取到的最优值 =====")
                print(extracted_value)
                print("说明：常规重试失败后，从本题历史可执行 Model+Code 候选中选择并写入。")
                print(f"结果已追加到: {RESULT_FILE_PATH}")
            elif final_status == "NO_BEST_SOLUTION":
                append_result_value(RESULT_FILE_PATH, None)
                append_result_detail(RESULT_DETAIL_FILE_PATH, row_data, None, "no_best_solution", "no_best_solution")
                print("\n===== 结果类型 =====")
                print("No Best Solution（无可行解或检测认为属于合理无解）")
                print(f"结果已追加到: {RESULT_FILE_PATH}")
            else:
                append_result_value(RESULT_FILE_PATH, "Code Error")
                append_result_detail(
                    RESULT_DETAIL_FILE_PATH,
                    row_data,
                    "Code Error",
                    "error",
                    classify_error_type(final_state.get("error_message", "")),
                    final_state.get("error_message", ""),
                )
                print("\n===== 结果类型 =====")
                print("Code Error（流程失败或超过重试上限）")
                print(f"结果已追加到: {RESULT_FILE_PATH}")

            print("\n========== 文件保存完成 ==========")
            print(f"运行日志: {log_file_path}")
            print(f"建模结果: {model_file_path}")
            print(f"代码结果: {code_file_path}")
            print(f"工作流状态: {final_state_path}")

        except Exception as exc:
            tb = traceback.format_exc()
            print("\n========== WORKFLOW EXCEPTION ==========")
            print(tb)
            save_json_file(final_state_path, {
                "final_status": "ERROR",
                "error_message": str(exc),
                "traceback": tb,
                "row_index": row_index,
                "query_text": query_text,
            })
            append_result_value(RESULT_FILE_PATH, "Code Error")
            append_result_detail(
                RESULT_DETAIL_FILE_PATH,
                row_data,
                "Code Error",
                "error",
                classify_error_type(tb),
                str(exc),
            )
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr

# =====================================
# 16. 主程序
# =====================================

if __name__ == "__main__":
    all_rows = configure_run(globals(), "no_retrieval")
    ensure_dir(LOG_ROOT_DIR)
    ensure_dir(LOG_DIR)
    ensure_dir(RESULT_ROOT_DIR)
    ensure_dir(RESULT_DIR)

    init_result_csv(RESULT_FILE_PATH)
    init_result_detail_csv(RESULT_DETAIL_FILE_PATH)

    print("========== 开始读取数据集 ==========")
    print(f"数据集路径: {DATASET_PATH}")
    print(f"日志目录  : {LOG_DIR}")
    print(f"结果目录  : {RESULT_DIR}")
    print(f"结果文件  : {RESULT_FILE_PATH}")
    print(f"Provider Modeling : {PROVIDER_MODELING}")
    print(f"Provider Coding   : {PROVIDER_CODING}")
    print(f"Provider Judge    : {PROVIDER_JUDGE}")
    print(f"建模模型            : {MODELING_MODEL}")
    print(f"代码模型            : {CODING_MODEL}")
    print(f"检测模型            : {JUDGE_MODEL}")
    print(f"Enable Validation Agent: {ENABLE_VALIDATION_AGENT}")
    print(f"MAX_SAMPLES         : {MAX_SAMPLES}")
    print(f"START_SOURCE_ROW    : {START_SOURCE_ROW}")
    print(f"END_SOURCE_ROW      : {END_SOURCE_ROW}")
    print(f"RETRY_FROM_RESULT   : {RETRY_FROM_RESULT_PATH}")
    print(f"RETRY_ROWS_PATH     : {RETRY_ROWS_PATH}")
    print(f"LLM_API_ATTEMPTS    : {LLM_API_MAX_ATTEMPTS}")
    print("===================================\n")

    print(f"本次实际处理 {len(all_rows)} 条样本。\n")

    for idx, row in enumerate(all_rows, start=1):
        print(f"\n\n############ 开始处理第 {idx}/{len(all_rows)} 条样本 ############")
        try:
            process_single_problem(
                row_data=row,
                provider_modeling=PROVIDER_MODELING,
                provider_coding=PROVIDER_CODING,
                provider_judge=PROVIDER_JUDGE,
                modeling_model=MODELING_MODEL,
                coding_model=CODING_MODEL,
                judge_model=JUDGE_MODEL,
                auto_run_code=AUTO_RUN_CODE,
                execution_timeout=EXECUTION_TIMEOUT,
            )
        except Exception as e:
            print(f"第 {idx} 条样本处理失败，错误信息: {e}")
            append_result_value(RESULT_FILE_PATH, "Code Error")
            append_result_detail(
                RESULT_DETAIL_FILE_PATH,
                row,
                "Code Error",
                "error",
                classify_error_type(traceback.format_exc()),
                str(e),
            )

    print("\n全部样本处理完成。")
