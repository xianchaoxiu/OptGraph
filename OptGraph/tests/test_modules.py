import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

from behavior_check import check_behavior, data_groups, format_behavior_report, rewrite_literals
from code_safety import data_changes, repair_violations, text_numbers, unsafe_operations
from execution_tools import apply_evidence_gate, execute_generated_code, extract_optimal_value
from experiments.compare_runs import compare, mcnemar_exact
from experiments.leakage_check import check
from experiments.repair_transitions import transitions
from GraphRAGConstruction.graph_maintenance import applicability_prior, prune_online_variants, record_usage, run_outcome
from local_config import infer_provider_from_model
from prompt_profiles import apply_profile
from run_checkpoint import load_resume_state, run_identity, save_graph_checkpoint


class ExecutionTests(unittest.TestCase):
    def test_extracts_values(self):
        cases = {
            "result: 1,234.5": 1234.5, "result: 1234567": 1234567.0, "result: -3.5e2": -350.0, "result: .5": 0.5,
            "Objective Value: 7\nresult: 8": 8.0, "result: None": None, "result: inf": None, "": None,
            "最优值: 12": 12.0, "Best objective 4.2e+01, best bound": 42.0, "result: 3\nresult: 1,2": 1.0,
        }
        for text, expected in cases.items():
            self.assertEqual(extract_optimal_value(text), expected, text)

    def test_timeout_output_is_text(self):
        result = execute_generated_code("import time\nprint('started', flush=True)\ntime.sleep(5)", 1)
        self.assertTrue(result["timed_out"])
        self.assertIn("started", result["stdout"])
        json.dumps(result)

    def test_unsafe_program_is_not_run(self):
        result = execute_generated_code("import subprocess\nprint('result:', 1)", 5)
        self.assertFalse(result["success"])
        self.assertIn("subprocess", result["stderr"])

    def test_evidence_gate(self):
        finish = {"retry_target": "finish", "overall_passed": True, "feedback": ""}
        self.assertIs(apply_evidence_gate(finish, {"success": True}, 3.0), finish)
        for execution, value in (({"success": True}, None), ({"success": False}, None), (None, None)):
            gated = apply_evidence_gate(finish, execution, value)
            self.assertEqual((gated["retry_target"], gated["overall_passed"]), ("repair", False))
        no_solution = {"retry_target": "no_solution"}
        self.assertIs(apply_evidence_gate(no_solution, {"success": True}, None), no_solution)
        self.assertEqual(apply_evidence_gate(no_solution, {"success": False}, None)["retry_target"], "repair")


class SafetyTests(unittest.TestCase):
    def test_operations(self):
        self.assertEqual(len(unsafe_operations("from os import path\nopen('x')\neval('1')")), 3)
        self.assertEqual(unsafe_operations("import pulp, math\nfrom scipy.optimize import minimize"), [])
        self.assertEqual(unsafe_operations("def broken("), [])

    def test_repair_must_keep_stated_data(self):
        problem = "Capacity is 1,500 kg and profit is 12.5% of 40."
        self.assertEqual(text_numbers(problem), {1500.0, 12.5, 0.125, 40.0})
        self.assertEqual(data_changes("cap = 1500; p = 40; guess = 7", "cap = 1600; p = 40", problem), [1500.0])
        self.assertEqual(repair_violations("cap = 1500", "cap = 1500\nx = 3", problem), [])


class BehaviorTests(unittest.TestCase):
    PROGRAM = "cost = {'a': 3, 'b': 5}\ndemand = 40\nlimit = 90\nprint('result:', cost['a'] * demand)"

    def test_groups_and_rewrite(self):
        groups = dict(data_groups("data = {'cost': [3, 5], 'cap': 7}\nM = 1000\nfor i in range(9):\n    y = data['cap'] * 4\n名 = '量'; z = 6"))
        self.assertEqual([len(groups[name]) for name in ("data['cost']", "data['cap']", "z")], [2, 1, 1])
        self.assertNotIn("M", groups)
        self.assertEqual(sum(len(items) for items in groups.values()), 5)
        code = "名 = '量'; z = 6"
        (_, literals), = data_groups(code)
        self.assertEqual(rewrite_literals(code, dict.fromkeys(literals, 100.0)), "名 = '量'; z = 600")

    def test_report(self):
        report = check_behavior(self.PROGRAM, "Demand is 40, the limit is 90, costs are 3 and 5, and overtime is 77.", 120.0, 10)
        self.assertEqual([item["parameter"] for item in report["inert"]], ["limit"])
        self.assertEqual(report["missing_numbers"], [77.0])
        self.assertIn("limit", format_behavior_report(report))


class PromptTests(unittest.TestCase):
    PROMPT = "Role.\n\n1. General rule:\n   - keep\n   - For MAMO Easy, drop\n\n2. **NL4OPT benchmark conventions**:\n   - drop too\n\n3. Last rule."

    def test_profiles(self):
        self.assertEqual(apply_profile(self.PROMPT, "benchmark"), self.PROMPT)
        generic = apply_profile(self.PROMPT, "generic")
        self.assertIn("keep", generic)
        self.assertIn("Last rule", generic)
        self.assertNotIn("drop", generic)
        with self.assertRaises(ValueError):
            apply_profile(self.PROMPT, "other")


class ConfigTests(unittest.TestCase):
    def test_provider(self):
        self.assertEqual([infer_provider_from_model(name) for name in ("gpt-6.3", "gemini-4", "MiniMax-M2.5")],
                         ["openai", "gemini", "minimax"])
        with self.assertRaises(ValueError):
            infer_provider_from_model("unknown-model")


class GraphMaintenanceTests(unittest.TestCase):
    GRAPH = {
        "nodes": [
            {"id": "seed", "type": "Variant"}, {"id": "bad", "type": "Variant", "source": "online_update_row_3"},
            {"id": "shared", "type": "TypicalError"}, {"id": "own", "type": "ProblemDescription"},
        ],
        "edges": [{"source": "seed", "target": "shared"}, {"source": "bad", "target": "shared"}, {"source": "bad", "target": "own"}],
    }

    def test_prior_and_pruning(self):
        graph = copy.deepcopy(self.GRAPH)
        self.assertEqual(applicability_prior(graph["nodes"][0]), 0.0)
        for _ in range(5):
            record_usage(graph, ["seed", "bad"], "failed")
        self.assertLess(applicability_prior(graph["nodes"][0]), 0)
        self.assertEqual(prune_online_variants(graph), ["bad"])
        self.assertEqual([node["id"] for node in graph["nodes"]], ["seed", "shared"])
        self.assertEqual(len(graph["edges"]), 1)
        self.assertEqual(prune_online_variants(graph), [])

    def test_outcome(self):
        self.assertEqual(run_outcome({"final_status": "SUCCESS"}), "supported")
        self.assertEqual(run_outcome({"final_status": "SUCCESS", "code_retry_count": 1}), "neutral")
        self.assertEqual(run_outcome({"final_status": "FALLBACK_SUCCESS"}), "failed")


class RunAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.dataset = self.write("data.csv", ["Query", "Label"], [["q1", 10], ["q2", 20], ["q3", 30], ["q4", 40]])

    def write(self, name, header, rows):
        path = self.root / name
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows([header, *rows])
        return path

    def results(self, name, values):
        return self.write(name, ["row_index", "prediction"], [[index, value] for index, value in enumerate(values, start=2)])

    def test_compare(self):
        first = [self.results("a1.csv", [10, 20, 30, 0]), self.results("a2.csv", [10, 20, 0, 0])]
        second = [self.results("b1.csv", [10, 0, 0, 41])]
        report = compare(self.dataset, first, second)
        self.assertEqual(report["first"]["per_run_pct"], [75.0, 50.0])
        self.assertEqual((report["only_first_correct"], report["only_second_correct"]), (1, 0))
        self.assertEqual(compare(self.dataset, first, second, "within5")["second"]["accuracy_pct"], 50.0)
        self.assertEqual(mcnemar_exact([1] * 6, [0] * 6), (6, 0, 0.03125))

    def test_transitions(self):
        states = {
            2: ([10, 10], 10, 1), 3: ([0, 20], 20, 1), 4: ([30, 0], 0, 1), 5: ([0], 0, 0),
        }
        for index, (values, final, repairs) in states.items():
            folder = self.root / "log" / str(index)
            folder.mkdir(parents=True)
            (folder / "final_state_x.json").write_text(json.dumps({
                "execution_attempts": [{"extracted_value": value} for value in values],
                "extracted_value": final, "code_retry_count": repairs,
            }))
        report = transitions({2: 10.0, 3: 20.0, 4: 30.0, 5: 40.0}, self.root / "log")
        self.assertEqual((report["triggered"], report["net_gain"]), (3, 0))
        self.assertEqual(report["success_rate_as_usually_reported_pct"], 66.67)
        self.assertEqual(report["true_repair_rate_pct"], 100.0)
        self.assertEqual(report["trigger_recall_pct"], 50.0)

    def test_leakage(self):
        query = "a factory makes two products with one shared machine for forty hours each week"
        report = check({2: query, 3: "completely different words appear in this other statement about trucks and depots"}, [("card", query)])
        self.assertEqual([hit["row_index"] for hit in report["hits"]], [2])

    def test_resume(self):
        details = self.results("evaluated_raw.csv", [1, 2])
        config = {"dataset": {"path": "/a", "sha256": "x"}, "arm": "graph"}
        (self.root / "run_config.json").write_text(json.dumps({**config, "identity": run_identity(config)}))
        moved = {"dataset": {"path": "/b", "sha256": "x"}, "arm": "graph"}
        self.assertEqual(load_resume_state(self.root, details, moved, False), ({2, 3}, None))
        with self.assertRaisesRegex(ValueError, "arm"):
            load_resume_state(self.root, details, {**config, "arm": "flat"}, False)
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_resume_state(self.root, details, config, True)
        save_graph_checkpoint(self.root, {"nodes": []}, details)
        self.assertEqual(load_resume_state(self.root, details, config, True), ({2, 3}, {"nodes": []}))


if __name__ == "__main__":
    unittest.main()
