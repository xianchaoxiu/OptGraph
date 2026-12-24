"""End-to-end tests of the three workflows with a scripted model. No API call is made."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = '''
import json, runpy, sys
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
import langchain_openai

MODEL = json.dumps({"problem_summary": "s", "problem_type": "LP", "objective": {"name": "z", "sense": "maximize",
    "description": "d", "expression": "3x", "latex": "3x"}, "constraints": [], "decision_variables": []})
REVIEW = {"overall_passed": True, "model_passed": True, "code_passed": True, "execution_passed": True,
          "retry_target": "finish", "reason_category": "ok", "feedback": "fine"}
UPDATE = json.dumps({"updates": [{"variant_id": "v", "problem_type": "Test", "variant": "Test pattern", "description": "d",
    "math_model": "m", "code_snippet": "c", "keywords": ["k"], "errors": [
        {"error_type": "E", "typical_error": "first mistake about capacity", "fix_hint": "one"},
        {"error_type": "E", "typical_error": "second unrelated issue with integrality", "fix_hint": "two"}]}]})
seen = {"review": [], "update": []}
SCENARIO = sys.argv.pop(1)

def reply(value):
    messages = value.to_messages() if hasattr(value, "to_messages") else value
    system, user = messages[0].content, messages[-1].content
    if "updating a GraphRAG" in system:
        seen["update"].append(user)
        return AIMessage(content=UPDATE)
    role = system.strip().splitlines()[0]
    if "reviewer" in role or "审查专家" in role:
        seen["review"].append(user)
        return AIMessage(content=json.dumps(REVIEW))
    if "repairing" in role or "修复专家" in role:
        return AIMessage(content="cap = 40\\nprint('result:', 3 * cap)")
    if "programming" in role or "编程专家" in role:
        first = {"ok": "cap = 40\\nprint('result:', 3 * cap)", "silent": "cap = 40\\nprint('done')"}[SCENARIO]
        return AIMessage(content=first)
    return AIMessage(content=MODEL)

langchain_openai.ChatOpenAI = lambda **kwargs: RunnableLambda(reply)
target = sys.argv.pop(1)
sys.argv[0] = target
try:
    if target.endswith(".py"):
        runpy.run_path(target, run_name="__main__")
    else:
        runpy.run_module(target, run_name="__main__")
finally:
    print("SEEN" + json.dumps(seen))
'''


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name)
        subprocess.run([sys.executable, "GraphRAGConstruction/build_or_benchmark_graphrag.py", "--output-dir", str(cls.root / "assets")],
                       cwd=ROOT, check=True, capture_output=True)
        (cls.root / "driver.py").write_text(textwrap.dedent(DRIVER), encoding="utf-8")
        (cls.root / "data.csv").write_text("Query,Label\nCapacity is 40 and profit is 3 per unit. Maximize profit.,120\n"
                                           "Capacity is 40 and profit is 3 per unit. Maximize total profit.,120\n", encoding="utf-8")

    def run_workflow(self, name, target="WorkFlow.py", scenario="ok", **settings):
        """Run in a copy, so that LOG and RESULT never appear in the project."""
        copy = self.root / name
        if not copy.exists():
            shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("LOG", "RESULT", "Dataset", "RAG", "__pycache__", ".env"))
        environment = {
            **{key: value for key, value in os.environ.items() if not key.startswith("OPTGRAPH_")},
            "OPENAI_API_KEY": "test", "GEMINI_API_KEY": "test", "RAG_ENABLE_REAL_EMBEDDING": "0",
            "GRAPH_RAG_FILE_PATH": str(self.root / "assets/or_benchmark_graphrag.json"),
            "RAG_FILE_PATH": str(self.root / "assets/OR_Benchmark_ModelingPattern_RAG.csv"),
            "DATASET_PATH": str(self.root / "data.csv"), "PYTHONPATH": str(copy), "PYTHONUTF8": "1", **settings,
        }
        process = subprocess.run([sys.executable, str(self.root / "driver.py"), scenario, target],
                                 cwd=copy, env=environment, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(process.returncode, 0, process.stdout[-3000:] + process.stderr[-3000:])
        seen = json.loads(process.stdout.rsplit("SEEN", 1)[1])
        results = sorted((copy / "RESULT").iterdir())
        rows = next(results[-1].glob("*evaluated_raw*.csv")).read_text(encoding="utf-8").splitlines()[1:]
        return results[-1], rows, seen, process.stdout

    def test_default_run(self):
        _, rows, seen, _ = self.run_workflow("default")
        self.assertEqual([row.split(",")[2:4] for row in rows], [["120.0", "ok"]] * 2)
        self.assertEqual(seen["update"], [])                      # online updates are opt-in
        self.assertNotIn("行为验证线索", seen["review"][0])

    def test_retrieval_arms_start(self):
        try:
            import tiktoken
            tiktoken.get_encoding("cl100k_base")
        except Exception as exc:
            self.skipTest(f"tokenizer data unavailable: {exc}")
        for arm in ("none", "flat", "structured", "graph"):
            result, rows, _, _ = self.run_workflow(f"arm_{arm}", OPTGRAPH_RETRIEVAL_ARM=arm)
            self.assertEqual(len(rows), 2)
            self.assertEqual(json.loads((result / "run_config.json").read_text())["retrieval_arm"], arm)

    def test_missing_value_is_repaired_before_success(self):
        _, rows, seen, _ = self.run_workflow("gate", scenario="silent", MAX_SAMPLES="1")
        self.assertEqual(rows[0].split(",")[2:4], ["120.0", "ok"])
        self.assertEqual(len(seen["review"]), 2)
        _, rows, _, _ = self.run_workflow("gate_off", scenario="silent", MAX_SAMPLES="1", OPTGRAPH_EVIDENCE_GATE="0")
        self.assertIn("No Best Solution", rows[0])                # the original behavior

    def test_optional_modules_and_resume(self):
        settings = dict(OPTGRAPH_ONLINE_UPDATE="1", OPTGRAPH_GRAPH_FEEDBACK="1", OPTGRAPH_BEHAVIOR_CHECK="1",
                        OPTGRAPH_REPAIR_GUARD="1", OPTGRAPH_PROMPT_PROFILE="generic")
        result, rows, seen, _ = self.run_workflow("full", scenario="silent", **settings)
        self.assertEqual(len(rows), 2)
        self.assertIn("行为验证线索", seen["review"][1])
        self.assertIn('"rounds"', seen["update"][0])
        self.assertIn("没有输出可解析的数值结果", seen["update"][0])      # the rejected round reaches the updater
        graph = json.loads((result / "or_benchmark_graphrag_final.json").read_text(encoding="utf-8"))
        errors = {node["text"] for node in graph["nodes"] if node["type"] == "TypicalError"}
        self.assertTrue({"first mistake about capacity", "second unrelated issue with integrality"} <= errors)
        self.assertTrue(any(node.get("usage") for node in graph["nodes"]))

        details = result / "evaluated_raw.csv"                    # simulate a stop after the first problem
        checkpoint = json.loads((result / "graph_checkpoint.json").read_text(encoding="utf-8"))
        details.write_text("\n".join(details.read_text(encoding="utf-8").splitlines()[:2]) + "\n", encoding="utf-8")
        checkpoint["completed_rows"] = checkpoint["completed_rows"][:1]
        (result / "graph_checkpoint.json").write_text(json.dumps(checkpoint), encoding="utf-8")
        resumed, rows, _, output = self.run_workflow("full", scenario="silent", OPTGRAPH_RESUME_RUN=result.name, **settings)
        self.assertEqual((resumed.name, len(rows)), (result.name, 2))
        self.assertIn("已完成 1 条，剩余 1 条", output)

    def test_controls_share_the_gate(self):
        for number, module in enumerate(("experiments.WorkFlowNoRAG", "experiments.WorkFlowRAG")):
            _, rows, seen, _ = self.run_workflow(f"control_{number}", module, "silent", MAX_SAMPLES="1")
            self.assertEqual(rows[0].split(",")[2:4], ["120.0", "ok"])
            self.assertEqual(len(seen["review"]), 2)


if __name__ == "__main__":
    unittest.main()
