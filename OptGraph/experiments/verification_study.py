"""How much does each verification mechanism see? A controlled fault-injection study.

Reference programs with known optima (LogiOR, gurobipy) receive typical modeling errors, one at a
time. Every faulty model then passes through several verification mechanisms, and the study counts
which errors each mechanism notices. Rewrites that preserve the model measure false alarms.
No language model is involved, so the result isolates verification from generation.

Faults       drop a constraint family, flip an inequality, relax an equality, scale a right-hand
             side by 1.2, drop an objective component, flip the objective, relax integrality
Rewrites     scale a family by 2, add an implied constraint, write an inequality with a slack
             variable, minimize -f instead of maximizing f
Mechanisms   status     the program runs and the solver reports an optimum
             obj5, obj  the objective matches the reference label within 5% or 1e-6
             feas       the solution satisfies the reference constraints
             multiK     the objective matches the reference on K perturbed data sets as well
             inert      no reference: some parameter never moves the objective when scaled by 0.01 and 100

A constraint family is the set of constraints created at one source line. A fault counts as
confirmed when the objective, the feasibility check, or one of ten separate perturbed data sets
tells it apart from the reference; the remaining faults may be equivalent to the original model.

    python experiments/verification_study.py --programs <logior.json> --output-dir <dir>
"""

import argparse
import ast
import contextlib
import csv
import io
import json
import multiprocessing
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from behavior_check import FACTORS, data_groups, data_literals, rewrite_literals

TOLERANCE = 1e-6
MULTI_INSTANCES, ORACLE_INSTANCES = 5, 10
MAX_PARAMETERS = 12
MAX_REFERENCE_SECONDS = 0.1      # each program is solved a few thousand times
CONSTRAINT_CALLS = {"addConstr", "addConstrs", "addQConstr", "addLConstr", "addRange"}
VARIABLE_CALLS = {"addVar", "addVars", "addMVar"}
MECHANISMS = ("status", "obj5", "obj", "feas", "obj+feas", "multi1", "multi3", "multi5", "inert")


class Hook(ast.NodeTransformer):
    """Send variable, constraint, and optimize calls through the recorder."""

    def visit_Call(self, node):
        self.generic_visit(node)
        name = getattr(node.func, "attr", "")
        if name in CONSTRAINT_CALLS or name.startswith("addGenConstr"):
            kind = "__constraint__"
        elif name in VARIABLE_CALLS:
            kind = "__variable__"
        elif name == "optimize":
            if node.args or node.keywords:       # lazy constraints live outside the model
                raise ValueError("uses a solver callback")
            return ast.copy_location(ast.Call(ast.Name("__optimize__", ast.Load()), [node.func.value], []), node)
        else:
            return node
        return ast.copy_location(
            ast.Call(ast.Name(kind, ast.Load()), [ast.Constant(node.lineno), node.func, *node.args], node.keywords), node)


def members(created):
    # hasattr() on a constraint that is not in the model yet raises GurobiError, so test the type.
    if isinstance(created, dict):
        return list(created.values())
    if type(created).__name__ in {"MVar", "MConstr", "MQConstr", "MGenConstr"}:
        return list(created.reshape(-1).tolist())
    return [created]


class Run:
    def __init__(self):
        self.constraints, self.variables = defaultdict(list), defaultdict(list)
        self.model, self.optimize_calls, self.error = None, 0, ""
        self.result, self.values, self.size, self.runtime, self.inspected = None, None, None, 0.0, None
        self.original_variables, self.out_of_bounds = [], False


def compile_program(source):
    tree = ast.fix_missing_locations(Hook().visit(ast.parse(source)))
    return compile(tree, "<program>", "exec")


def execute(program, change=None, time_limit=1.0, inspect=None):
    """Run one hooked program and return the Run.

    `change` edits the model just before the solve. `inspect` reads the solved model while it is
    still open, because some programs close it on return; its result is stored as `inspected`.
    """
    from gurobipy import GRB
    run = Run()

    def constraint(line, function, *args, **kwargs):
        created = function(*args, **kwargs)
        run.constraints[line] += members(created)
        return created

    def variable(line, function, *args, **kwargs):
        created = function(*args, **kwargs)
        run.variables[line] += members(created)
        return created

    def optimize(model):
        run.optimize_calls += 1
        for name, value in (("OutputFlag", 0), ("Threads", 1), ("TimeLimit", time_limit), ("MIPGap", 1e-9), ("Seed", 1)):
            model.setParam(name, value)
        model.update()
        run.model = model
        run.original_variables = model.getVars()
        if change:
            change(run)
            model.update()
        run.result, run.values = ("no optimum", None), None
        model.optimize()
        if model.Status == GRB.OPTIMAL:
            run.result = ("optimal", model.ObjVal)
            run.values = [item.X for item in run.original_variables]
        elif model.Status == GRB.TIME_LIMIT:
            run.result = ("timeout", None)
        run.size, run.runtime = (model.NumVars, model.NumConstrs + model.NumQConstrs), model.Runtime
        if inspect:
            run.inspected = inspect(run)

    scope = {"__name__": "__main__", "__constraint__": constraint, "__variable__": variable, "__optimize__": optimize}
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            exec(program, scope)
        except Exception as exc:                 # reading a solution after a failed solve raises
            if run.model is None:
                raise
            run.error = str(exc)
    if run.model is None:
        raise RuntimeError("the program never called optimize()")
    return run


def same(first, second, tolerance=TOLERANCE):
    """Compare two outcomes; None when a time limit makes them incomparable."""
    if "timeout" in (first[0], second[0]):
        return None
    if first[0] != second[0]:
        return False
    return first[1] is None or abs(first[1] - second[1]) <= tolerance * max(1.0, abs(second[1]))


# ---------------------------------------------------------------- faults and rewrites

def linear(items):
    return [item for item in items if type(item).__name__ == "Constr"]


def quadratic(items):
    return [item for item in items if type(item).__name__ == "QConstr"]


def drop_family(line):
    def change(run):
        run.model.remove(run.constraints[line])
    return change


def set_sense(line, mapping):
    def change(run):
        for item in linear(run.constraints[line]):
            item.Sense = mapping.get(item.Sense, item.Sense)
        for item in quadratic(run.constraints[line]):
            item.QCSense = mapping.get(item.QCSense, item.QCSense)
    return change


def scale_rhs(line):
    def change(run):
        for item in linear(run.constraints[line]):
            item.RHS *= 1.2
        for item in quadratic(run.constraints[line]):
            item.QCRHS *= 1.2
    return change


def objective_without(model, removed):
    import gurobipy as gp
    objective = model.getObjective()
    result = gp.QuadExpr()
    part = objective
    if isinstance(objective, gp.QuadExpr):
        part = objective.getLinExpr()
        for i in range(objective.size()):
            if not {objective.getVar1(i).index, objective.getVar2(i).index} & removed:
                result += objective.getCoeff(i) * objective.getVar1(i) * objective.getVar2(i)
    for i in range(part.size()):
        if part.getVar(i).index not in removed:
            result += part.getCoeff(i) * part.getVar(i)
    return result + part.getConstant()


def drop_objective_group(line):
    def change(run):
        removed = {item.index for item in run.variables[line]}
        run.model.setObjective(objective_without(run.model, removed), run.model.ModelSense)
    return change


def flip_objective(run):
    run.model.ModelSense = -run.model.ModelSense


def relax_integrality(run):
    for item in run.original_variables:
        if item.VType in "BI":
            item.VType = "C"


def scale_family(line):
    def change(run):
        for item in linear(run.constraints[line]):
            run.model.addLConstr(2 * run.model.getRow(item), item.Sense, 2 * item.RHS)
            run.model.remove(item)
    return change


def add_implied(line):
    def change(run):
        for item in linear(run.constraints[line]):
            if item.Sense in "<>":
                slack = max(1.0, abs(item.RHS)) * (1 if item.Sense == "<" else -1)
                run.model.addLConstr(run.model.getRow(item), item.Sense, item.RHS + slack)
    return change


def use_slack(line):
    def change(run):
        for item in linear(run.constraints[line]):
            if item.Sense in "<>":
                extra = run.model.addVar(lb=0.0)
                sign = 1 if item.Sense == "<" else -1
                run.model.addLConstr(run.model.getRow(item) + sign * extra, "=", item.RHS)
                run.model.remove(item)
    return change


def negate_objective(run):
    run.model.setObjective(-1 * run.model.getObjective(), -run.model.ModelSense)


def build_changes(reference):
    """All single faults and rewrites that apply to this model. Each one is addressed by source line."""
    changes = []
    for line, items in sorted(reference.constraints.items()):
        senses = {item.Sense for item in linear(items)} | {item.QCSense for item in quadratic(items)}
        sides = [item.RHS for item in linear(items)] + [item.QCRHS for item in quadratic(items)]
        changes.append(("fault", "drop_constraint", drop_family(line)))
        if senses & {"<", ">"}:
            changes.append(("fault", "flip_inequality", set_sense(line, {"<": ">", ">": "<"})))
        if "=" in senses:
            changes.append(("fault", "relax_equality", set_sense(line, {"=": "<"})))
        if any(abs(side) > 1e-9 for side in sides):
            changes.append(("fault", "wrong_rhs", scale_rhs(line)))
        if linear(items):
            changes.append(("rewrite", "scale_constraint", scale_family(line)))
            if senses & {"<", ">"}:
                changes.append(("rewrite", "implied_constraint", add_implied(line)))
                changes.append(("rewrite", "slack_variable", use_slack(line)))
    in_objective = {
        line for line, items in reference.variables.items()
        if objective_size(objective_without(reference.model, {item.index for item in items}))
        < objective_size(objective_without(reference.model, set()))
    }
    if len(in_objective) > 1:
        changes += [("fault", "drop_objective_term", drop_objective_group(line)) for line in sorted(in_objective)]
    changes.append(("fault", "flip_objective", flip_objective))
    if any(item.VType in "BI" for item in reference.original_variables):
        changes.append(("fault", "relax_integrality", relax_integrality))
    changes.append(("rewrite", "negate_objective", negate_objective))
    return changes


def objective_size(expression):
    return expression.size() + expression.getLinExpr().size()


# ---------------------------------------------------------------- verification

def violates_reference(program, candidate):
    """Fix the candidate solution in the reference model and test feasibility."""
    def fix(run):
        for item, value in zip(run.original_variables, candidate.values, strict=True):
            if item.VType in "BI":
                value = round(value) if abs(value - round(value)) <= 1e-5 else value
            # Bounds are part of the model: a value outside them has to stay infeasible.
            if value < item.LB - 1e-5 or value > item.UB + 1e-5:
                run.out_of_bounds = True
            item.LB = item.UB = value
        run.model.setParam("FeasibilityTol", 1e-5)
        run.model.setParam("IntFeasTol", 1e-5)
        run.model.setObjective(0)

    checked = execute(program, fix)
    return checked.out_of_bounds or checked.result[0] == "no optimum"


def perturbed_programs(source, literals, count, spread, generator):
    """Random data sets on which the reference program still runs."""
    programs = []
    for attempt in range(6 * count):
        if len(programs) == count or not literals:
            break
        width = spread / 2 ** (attempt // (2 * count))     # narrow the range when most draws are infeasible
        factors = {literal: generator.uniform(1 - width, 1 + width) for literal in literals}
        try:
            program = compile_program(rewrite_literals(source, factors))
            reference = execute(program).result
        except Exception:
            continue
        if reference[0] == "optimal":
            programs.append((program, reference))
    return programs


def disagreement(programs, change):
    """For each data set: True when the changed model differs, None when the comparison timed out."""
    verdicts = []
    for program, reference in programs:
        try:
            verdict = same(execute(program, change).result, reference)
        except Exception:
            verdict = False
        verdicts.append(None if verdict is None else not verdict)
    return verdicts


def has_inert_parameter(scaled, change, base):
    """True when some parameter leaves the objective unchanged in both directions."""
    for pair in scaled:
        moved = False
        for program in pair:
            try:
                verdict = same(execute(program, change).result, base)
            except Exception:
                verdict = False
            if verdict is not True:            # different, or undecided because of the time limit
                moved = True
                break
        if not moved:
            return True
    return False


def study_program(task):
    started = time.time()
    source, name = task["correct_program"], task["task_id"]
    record = {"task_id": name, "label": task["ground_truth"]}
    try:
        program = compile_program(source)
        reference = execute(program, time_limit=5.0, inspect=build_changes)
        base = reference.result
    except Exception as exc:
        return {**record, "excluded": f"{type(exc).__name__}: {str(exc)[:120]}"}, []
    if base[0] != "optimal":
        return {**record, "excluded": f"reference solve ended with {base[0]} {reference.error[:60]}".strip()}, []
    if reference.optimize_calls != 1:
        return {**record, "excluded": f"{reference.optimize_calls} optimize calls"}, []
    if reference.runtime > MAX_REFERENCE_SECONDS:
        return {**record, "excluded": f"solve time {reference.runtime:.2f} s"}, []
    record["objective"] = base[1]
    record["label_reproduced"] = bool(same(base, ("optimal", float(task["ground_truth"]))))

    generator = random.Random(f"verification-study-{name}")
    usable = []                                   # literals that can change without breaking the program
    for literal in data_literals(source):
        try:
            execute(compile_program(rewrite_literals(source, {literal: 1.1})), time_limit=0.5)
            usable.append(literal)
        except Exception:
            continue
    multi = perturbed_programs(source, usable, MULTI_INSTANCES, 0.2, generator)
    oracle = perturbed_programs(source, usable, ORACLE_INSTANCES, 0.5, generator)
    parameters = [literals for _, literals in data_groups(source)]
    tested = generator.sample(parameters, min(MAX_PARAMETERS, len(parameters)))
    scaled = [
        [compile_program(rewrite_literals(source, dict.fromkeys(literals, factor))) for factor in FACTORS]
        for literals in tested
    ]
    record.update(
        variables=reference.size[0], constraints=reference.size[1],
        families=len(reference.constraints), usable_literals=len(usable), parameters_tested=len(tested), multi_instances=len(multi),
        oracle_instances=len(oracle), inert_on_reference=has_inert_parameter(scaled, None, base),
    )
    rows = []
    for kind, operator, change in reference.inspected:
        row = {"task_id": name, "kind": kind, "operator": operator}
        try:
            candidate = execute(program, change)
        except Exception as exc:
            rows.append({**row, "error": str(exc)[:120]})
            continue
        result = candidate.result
        if result[0] == "timeout":
            rows.append({**row, "error": "time limit"})
            continue
        optimal = result[0] == "optimal"
        checks = {
            "status": not optimal,
            "obj5": not same(result, base, 0.05),
            "obj": not same(result, base),
            "feas": not optimal or violates_reference(program, candidate),
        }
        checks["obj+feas"] = checks["obj"] or checks["feas"]
        verdicts = disagreement(multi, change)
        for count in (1, 3, 5):
            checks[f"multi{count}"] = checks["obj"] or any(verdict is True for verdict in verdicts[:count])
        checks["inert"] = not optimal or has_inert_parameter(scaled, change, result)
        confirmed = checks["obj+feas"] or any(verdict is True for verdict in disagreement(oracle, change))
        rows.append({**row, **checks, "confirmed": confirmed, "error": ""})
    record["seconds"] = round(time.time() - started, 1)
    return record, rows


# ---------------------------------------------------------------- report

def clustered_interval(group, mechanism, samples=1000):
    """95% bootstrap interval in percent. Programs are resampled, since faults in one program are related."""
    programs = defaultdict(list)
    for row in group:
        programs[row["task_id"]].append(bool(row[mechanism]))
    counts = [(sum(flags), len(flags)) for flags in programs.values()]
    generator, rates = random.Random(0), []
    for _ in range(samples):
        draw = generator.choices(counts, k=len(counts))
        rates.append(100 * sum(hits for hits, _ in draw) / sum(size for _, size in draw))
    rates.sort()
    return [round(rates[int(0.025 * samples)], 1), round(rates[int(0.975 * samples) - 1], 1)]


def summarize(records, rows):
    included = [record for record in records if "excluded" not in record]
    valid = [row for row in rows if not row["error"]]
    summary = {
        "programs": len(records), "included": len(included),
        "excluded": {record["task_id"]: record["excluded"] for record in records if "excluded" in record},
        "label_reproduced": sum(record["label_reproduced"] for record in included),
        "label_mismatch": {record["task_id"]: [record["objective"], record["label"]] for record in included if not record["label_reproduced"]},
        "inert_on_reference": sum(record["inert_on_reference"] for record in included),
        "faults_and_rewrites": len(rows), "not_evaluated": len(rows) - len(valid), "groups": {},
    }
    groups = defaultdict(list)
    for row in valid:
        if row["kind"] == "fault":
            groups["fault/all"].append(row)
            groups[f"fault/{row['operator']}"].append(row)
            if row["confirmed"]:
                groups["confirmed/all"].append(row)
                groups[f"confirmed/{row['operator']}"].append(row)
        else:
            groups["rewrite/all"].append(row)
            groups[f"rewrite/{row['operator']}"].append(row)
    for name, group in sorted(groups.items()):
        summary["groups"][name] = {"count": len(group), "programs": len({row["task_id"] for row in group}), **{
            mechanism: {
                "flagged": (hits := sum(row[mechanism] for row in group)),
                "pct": round(100 * hits / len(group), 1), "ci95": clustered_interval(group, mechanism),
            } for mechanism in MECHANISMS
        }}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--programs", type=Path, required=True, help="logior.json with correct_program and ground_truth")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (multiprocessing.cpu_count() or 2) // 2))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    tasks = json.loads(args.programs.read_text(encoding="utf-8"))[: args.limit or None]
    records, rows = [], []
    with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for record, program_rows in pool.imap_unordered(study_program, tasks, chunksize=1):
            records.append(record)
            rows += program_rows
            print(f"[{len(records)}/{len(tasks)}] {record['task_id']}: {record.get('excluded') or str(len(program_rows)) + ' changes, ' + str(record['seconds']) + ' s'}", flush=True)
    records.sort(key=lambda record: str(record["task_id"]))
    rows.sort(key=lambda row: (str(row["task_id"]), row["kind"], row["operator"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "programs.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    with (args.output_dir / "changes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["task_id", "kind", "operator", *MECHANISMS, "confirmed", "error"])
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(records, rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "groups"}, indent=2))
    for name, group in summary["groups"].items():
        print(f"{name:34s} n={group['count']:4d} " + " ".join(f"{m}={group[m]['pct']:5.1f}" for m in MECHANISMS))


if __name__ == "__main__":
    main()
