import argparse
import csv
import json
import re
from itertools import combinations
from pathlib import Path


RAG_FILENAME = "OR_Benchmark_ModelingPattern_RAG.csv"
GRAPH_FILENAME = "or_benchmark_graphrag.json"
SEED_GRAPH_FILENAME = "or_benchmark_graphrag_seed.json"
SEED_DIR = Path(__file__).resolve().parents[1] / "markdown_seeds"


PATTERNS = [
    {
        "id": "or_direct_deterministic_calculation",
        "problem_type": "Deterministic OR Calculation",
        "variant": "Direct formula or derived KPI",
        "description": "The prompt asks for a computed value, total, capacity, availability, ratio, or KPI from stated constants and formulas, without asking the solver to choose an optimal decision.",
        "model": "Do not invent decision variables, artificial objectives, or capacity constraints. Extract the stated quantities and compute the requested value directly with arithmetic, recurrences, or table aggregation.",
        "code": "result = sum(value[t] * rate[t] for t in periods); print('result:', result)",
        "keywords": ["how many", "how much", "available in total", "by the start", "assuming", "calculate", "compute", "determine", "total", "kpi", "formula"],
        "dataset_scope": ["IndustryOR", "OptiBench", "OptMathBench"],
        "errors": [
            ("InventedOptimization", "A deterministic calculation is incorrectly turned into an optimization problem with invented decision variables or objectives.", "If the question only asks for a computed value and gives no objective to optimize, solve it as direct arithmetic and print the computed value."),
            ("WrongAggregationWindow", "The computation includes the wrong time periods or omits a stated period boundary.", "Track the exact horizon words such as before, by the start of, after, over, per year, and include only the relevant periods."),
            ("UnitOrRateMismatch", "Rates, units, or conversion factors are multiplied by the wrong quantity.", "Write the formula with units first, then substitute numbers. Do not mix production units, people, money, and capacity without the stated conversion rate."),
        ],
    },
    {
        "id": "or_general_lp_resource_allocation",
        "problem_type": "General Linear Programming",
        "variant": "Multi-activity resource allocation",
        "description": "Choose activity levels under several resource limits, usually maximizing profit/value or minimizing total cost.",
        "model": "Create one variable per activity. Add one linear constraint per resource or requirement. Use <= for capacities and >= for minimum requirements. Objective is the requested total profit, cost, time, or value.",
        "code": "x=model.addVars(activities, lb=0); model.addConstrs(quicksum(a[r,i]*x[i] for i in activities) <= cap[r] for r in resources); model.setObjective(quicksum(value[i]*x[i] for i in activities), GRB.MAXIMIZE)",
        "keywords": ["allocate", "allocation", "resource", "capacity", "limit", "profit", "cost", "activity", "unit"],
        "dataset_scope": ["NL4OPT", "MAMO_Easy", "IndustryOR", "OptiBench"],
        "errors": [
            ("ObjectiveDirection", "The model optimizes the opposite direction because profit/value and cost/time are confused.", "Use GRB.MAXIMIZE for profit, value, revenue, coverage; use GRB.MINIMIZE for cost, time, penalty, resource use."),
            ("MissingResource", "A stated resource limit is omitted or merged into an unrelated constraint.", "Enumerate every resource sentence and create one constraint for each distinct resource."),
            ("CoefficientMismatch", "Coefficients are assigned to the wrong activity or resource.", "Build a small activity-by-resource table before writing constraints, then map each row and column consistently."),
        ],
    },
    {
        "id": "or_simple_two_variable_lp",
        "problem_type": "General Linear Programming",
        "variant": "Two-variable textbook LP",
        "description": "A compact LP with two activities or products, individual bounds, and a shared resource constraint.",
        "model": "Use x and y as activity quantities. Add individual bounds x <= ux, y <= uy, lower bounds if stated, and shared constraints like a*x + b*y <= capacity.",
        "code": "x=model.addVar(lb=0); y=model.addVar(lb=0); model.addConstr(x <= ux); model.addConstr(y <= uy); model.addConstr(a*x+b*y <= cap); model.setObjective(px*x+py*y, GRB.MAXIMIZE)",
        "keywords": ["two", "both", "x", "y", "printer", "project", "product", "shared", "combined"],
        "dataset_scope": ["NL4OPT", "MAMO_Easy", "OptiBench"],
        "errors": [
            ("MissingSharedConstraint", "Only individual bounds are modeled while the combined/shared capacity is dropped.", "Add aggregate constraints separately from individual bounds."),
            ("UnnecessaryEquality", "Total capacity is forced as equality even when the statement only gives an upper bound.", "Use <= unless the text says exactly or all capacity must be used."),
            ("DomainMistake", "Count variables are continuous or divisible quantities are forced integer.", "Use integer for countable objects; use continuous for money, mass, length, time, or acreage unless stated otherwise."),
        ],
    },
    {
        "id": "or_min_cost_requirement",
        "problem_type": "Requirement Satisfaction",
        "variant": "Minimum-cost requirement fulfillment",
        "description": "Select quantities to satisfy demand, nutrition, service, or technical requirements at minimum cost or resource use.",
        "model": "The objective minimizes total cost. Requirement constraints use >=. Capacity, budget, or upper-limit constraints use <=.",
        "code": "model.setObjective(quicksum(cost[i]*x[i] for i in items), GRB.MINIMIZE); model.addConstrs(quicksum(req[k,i]*x[i] for i in items) >= demand[k] for k in requirements)",
        "keywords": ["minimize", "minimum", "least", "require", "requirement", "demand", "need", "at least", "cost"],
        "dataset_scope": ["NL4OPT", "MAMO_Easy", "MAMO_Complex", "IndustryOR"],
        "errors": [
            ("InequalityDirection", "Minimum requirements are written as <=, making the solution under-satisfy demand.", "Translate at least, minimum, require, need, demand into >=."),
            ("ObjectiveMetric", "The objective uses a feasible quantity rather than the requested minimized metric.", "Read the final question and minimize exactly the requested cost, time, penalty, or resource use."),
            ("OverconstrainedTotal", "A total amount is fixed even though the problem only requires at least that amount.", "Use == only for exact totals; otherwise use >= or <= as stated."),
        ],
    },
    {
        "id": "or_ratio_percentage",
        "problem_type": "Proportion Constraints",
        "variant": "Ratio and percentage constraints",
        "description": "Natural language states proportions such as at least 30 percent of total, at most twice another quantity, or a minimum share.",
        "model": "For x at least p percent of total, write x >= p*(x+y+...). For x at most k times y, write x <= k*y. Avoid division by variables.",
        "code": "model.addConstr(x >= p * quicksum(vars)); model.addConstr(x <= k*y)",
        "keywords": ["percent", "percentage", "ratio", "proportion", "share", "fraction", "times", "twice", "total"],
        "dataset_scope": ["NL4OPT", "MAMO_Easy", "IndustryOR", "OptiBench"],
        "errors": [
            ("WrongDenominator", "A percentage of total is modeled as a percentage of only one other variable.", "Identify the denominator. If the text says total, use the sum of all relevant variables."),
            ("RatioDirection", "At least k times is reversed into <= or at most k times is reversed into >=.", "For A at least k times B, write A >= k*B. For A at most k times B, write A <= k*B."),
            ("NonlinearDivision", "The model divides by a decision variable and becomes nonlinear unnecessarily.", "Cross multiply constants and keep the expression linear."),
        ],
    },
    {
        "id": "or_marketing_budget",
        "problem_type": "Marketing and Budget Allocation",
        "variant": "Advertising channel allocation",
        "description": "Allocate budget or ad counts across channels with spend limits, reach, frequency, or minimum campaign requirements.",
        "model": "Variables represent spend or ad counts by channel. Budget constraints use cost*quantity <= budget. Reach constraints use exposure coefficients.",
        "code": "ads=model.addVars(channels, lb=0, vtype=GRB.INTEGER); model.addConstr(quicksum(cost[c]*ads[c] for c in channels) <= budget); model.setObjective(quicksum(reach[c]*ads[c] for c in channels), GRB.MAXIMIZE)",
        "keywords": ["marketing", "advertising", "ads", "campaign", "channel", "budget", "reach", "audience", "frequency"],
        "dataset_scope": ["MAMO_Easy", "NL4OPT", "OptiBench"],
        "errors": [
            ("SpendVsCount", "Ad counts and spending variables are mixed without multiplying by cost per ad.", "If the variable is an ad count, multiply it by unit cost in the budget constraint."),
            ("WrongObjective", "The objective maximizes budget spent instead of reach, profit, or effect.", "Use the metric named in the question as the objective."),
            ("IntegerCounts", "Ad slots or campaigns are allowed to be fractional.", "Use integer variables for counts of ads, slots, posts, or campaigns."),
        ],
    },
    {
        "id": "or_production_capacity",
        "problem_type": "Production Planning",
        "variant": "Single-period production capacity",
        "description": "Decide production quantities for products under labor, machine, material, or component capacity constraints.",
        "model": "Variables are product quantities. Objective maximizes profit or minimizes production cost. Add one constraint per resource capacity and product-specific bounds.",
        "code": "q=model.addVars(products, lb=0); model.addConstrs(quicksum(use[r,p]*q[p] for p in products) <= cap[r] for r in resources); model.setObjective(quicksum(profit[p]*q[p] for p in products), GRB.MAXIMIZE)",
        "keywords": ["produce", "production", "manufacture", "factory", "machine", "labor", "raw material", "component", "product"],
        "dataset_scope": ["NL4OPT", "IndustryOR", "OptiBench"],
        "errors": [
            ("CapacityOmission", "A labor, machine, or material capacity is not modeled.", "Create a resource checklist and add one constraint for each resource."),
            ("ProfitDefinition", "Revenue is used as profit while variable costs should be subtracted.", "When costs and selling prices are both given, use unit profit = price minus cost unless the problem directly gives profit."),
            ("IntegerProduction", "Discrete units are fractional when products are indivisible.", "Use integer variables for indivisible products if the benchmark expects counts."),
        ],
    },
    {
        "id": "or_multi_period_inventory",
        "problem_type": "Production Planning",
        "variant": "Multi-period production, inventory, and workforce",
        "description": "Plan production, outsourcing, inventory, hiring, or firing across periods while satisfying period demand.",
        "model": "Index variables by period. Inventory balance is inventory[t-1] + production[t] + outsourcing[t] - demand[t] = inventory[t]. Workforce balance is workforce[t] = workforce[t-1] + hire[t] - fire[t].",
        "code": "model.addConstrs(inv[t-1]+prod[t]+outs[t]-demand[t] == inv[t] for t in periods); model.addConstrs(work[t] == work[t-1]+hire[t]-fire[t] for t in periods)",
        "keywords": ["period", "month", "inventory", "holding", "demand", "workforce", "hiring", "firing", "outsourcing"],
        "dataset_scope": ["IndustryOR", "OptiBench", "MAMO_Complex"],
        "errors": [
            ("BalanceEquation", "Inventory or workforce balance ignores the previous period state.", "Write recursive balance equations with t-1 state, inflow, outflow, and t state."),
            ("InitialState", "Initial inventory or workforce is not included in period 1.", "Use the given initial condition for the first period balance."),
            ("PeriodIndex", "A single aggregate demand constraint replaces period-specific constraints.", "Keep demand, capacity, and balance constraints indexed by period."),
        ],
    },
    {
        "id": "or_staffing_shift",
        "problem_type": "Scheduling and Staffing",
        "variant": "Shift coverage scheduling",
        "description": "Choose shift starts or staff levels so each time interval is covered by enough workers at minimum cost.",
        "model": "Variables are workers starting each shift. For each time interval, sum variables whose shifts cover it and require coverage >= demand.",
        "code": "start=model.addVars(shifts, lb=0, vtype=GRB.INTEGER); model.addConstrs(quicksum(cover[s,t]*start[s] for s in shifts) >= demand[t] for t in times)",
        "keywords": ["nurse", "staff", "shift", "coverage", "time period", "worker", "hospital", "schedule"],
        "dataset_scope": ["IndustryOR", "NL4OPT", "OptMathBench"],
        "errors": [
            ("CoverageDirection", "Coverage is constrained with <= demand, allowing understaffing.", "Use provided staff >= required staff for each interval."),
            ("ShiftCoverageMap", "A shift is counted in the wrong time interval.", "Build a binary cover[s,t] table before coding constraints."),
            ("FractionalWorkers", "The solution uses fractional workers or shifts.", "Use integer variables for staff counts and shift starts."),
        ],
    },
    {
        "id": "or_diet_blending",
        "problem_type": "Blending and Diet",
        "variant": "Diet, feed, or mixture blending",
        "description": "Mix ingredients or foods to satisfy nutrient, chemical, or quality bounds at minimum cost.",
        "model": "Variables are ingredient amounts. Nutrient minimums use >=. Toxicity, fat, impurity, or maximum composition use <=. Include a total amount constraint if specified.",
        "code": "amt=model.addVars(items, lb=0); model.addConstrs(quicksum(nutr[k,i]*amt[i] for i in items) >= min_req[k] for k in nutrients); model.setObjective(quicksum(cost[i]*amt[i] for i in items), GRB.MINIMIZE)",
        "keywords": ["diet", "meal", "food", "nutrient", "protein", "calories", "blend", "mixture", "ingredient"],
        "dataset_scope": ["NL4OPT", "MAMO_Complex", "OptiBench"],
        "errors": [
            ("NutrientDirection", "Minimum nutrition constraints are written as upper bounds.", "Use >= for minimum nutrition or quality requirements."),
            ("CompositionTotal", "Percentage quality constraints are applied to one ingredient instead of the whole mixture.", "Use percentage times total mixture amount."),
            ("MissingTotalAmount", "The required total amount of blend or meal is omitted.", "If a target total amount is stated, add sum ingredients == or >= that amount."),
        ],
    },
    {
        "id": "or_transportation",
        "problem_type": "Transportation and Flow",
        "variant": "Transportation supply-demand model",
        "description": "Ship goods from origins to destinations with origin supply and destination demand constraints, minimizing shipping cost.",
        "model": "Variables x[i,j] are shipment amounts. Origin constraints sum_j x[i,j] <= supply[i]. Destination constraints sum_i x[i,j] >= demand[j] or == demand[j] if exact.",
        "code": "x=model.addVars(origins,dests,lb=0); model.addConstrs(x.sum(i,'*') <= supply[i] for i in origins); model.addConstrs(x.sum('*',j) >= demand[j] for j in dests)",
        "keywords": ["transport", "ship", "shipment", "warehouse", "store", "origin", "destination", "supply", "demand"],
        "dataset_scope": ["NL4OPT", "MAMO_Complex", "IndustryOR", "OptiBench"],
        "errors": [
            ("SupplyDemandDirection", "Supply and demand inequalities are reversed.", "Supply is usually an upper bound at origins; demand is a lower or exact requirement at destinations."),
            ("IndexSummation", "The supply constraint sums origins instead of destinations or vice versa.", "For supply fix origin and sum destinations; for demand fix destination and sum origins."),
            ("UseAllSupply", "All supply is forced to ship even when unused supply is allowed.", "Use <= for supply unless the problem says all supply must be shipped."),
        ],
    },
    {
        "id": "or_network_flow",
        "problem_type": "Transportation and Flow",
        "variant": "Network flow and shortest path",
        "description": "Choose flows or paths through a node-arc network with conservation, capacity, cost, or shortest-path constraints.",
        "model": "Use arc variables. Flow conservation: outflow - inflow equals supply at source, -demand at sink, and 0 at intermediate nodes. For shortest path use binary arc variables and one-unit flow.",
        "code": "x=model.addVars(arcs, lb=0); model.addConstrs(quicksum(x[i,j] for j in out[n]) - quicksum(x[i,n] for i in inn[n]) == b[n] for n in nodes)",
        "keywords": ["network", "node", "arc", "edge", "source", "sink", "flow", "bandwidth", "shortest path"],
        "dataset_scope": ["MAMO_Complex", "IndustryOR", "OptMathBench"],
        "errors": [
            ("ConservationSign", "Flow conservation signs are inconsistent across nodes.", "Pick one convention, such as outflow minus inflow equals node supply, and use it everywhere."),
            ("CapacityMissing", "Arc capacities or bandwidth limits are ignored.", "Add x[i,j] <= capacity[i,j] for each capacitated arc."),
            ("PathContinuity", "Selected arcs do not form a continuous path.", "Use flow conservation or predecessor/successor constraints to enforce continuity."),
        ],
    },
    {
        "id": "or_routing_tsp_vrp",
        "problem_type": "Routing",
        "variant": "TSP, VRP, and route selection",
        "description": "Build routes visiting customers or cities while minimizing travel cost and satisfying visit, depot, capacity, or time-window constraints.",
        "model": "Binary x[i,j] indicates travel from i to j. Add exactly-one incoming and outgoing constraints for visited nodes. Add subtour elimination or flow/order variables. VRP adds vehicle capacity and depot constraints.",
        "code": "x=model.addVars(nodes,nodes,vtype=GRB.BINARY); model.addConstrs(quicksum(x[i,j] for j in nodes if j!=i)==1 for i in customers); model.addConstrs(quicksum(x[i,j] for i in nodes if i!=j)==1 for j in customers)",
        "keywords": ["route", "routing", "tsp", "vrp", "vehicle", "depot", "city", "visit", "tour", "delivery"],
        "dataset_scope": ["MAMO_Complex", "OptMathBench", "OptiBench"],
        "errors": [
            ("Subtour", "The route constraints allow multiple disconnected cycles.", "Add subtour elimination, MTZ/order variables, or a single-commodity flow formulation."),
            ("DegreeConstraint", "A customer can be entered or left more than once.", "Use exactly-one incoming and exactly-one outgoing constraints for each required customer."),
            ("DepotCapacity", "Vehicle capacity or depot start/end constraints are missing.", "For VRP, link each route to a vehicle, depot, and load capacity."),
        ],
    },
    {
        "id": "or_jobshop_scheduling",
        "problem_type": "Scheduling and Staffing",
        "variant": "Jobshop or flowshop makespan",
        "description": "Schedule operations on machines with processing times, precedence within jobs, and no-overlap constraints on shared machines.",
        "model": "Start time variables for operations. Completion = start + processing. Precedence constraints enforce job order. No-overlap constraints use binary disjunctions for operations sharing a machine. Minimize makespan.",
        "code": "start=model.addVars(ops, lb=0); Cmax=model.addVar(lb=0); model.addConstrs(start[next[o]] >= start[o]+p[o] for o in precedence); model.setObjective(Cmax, GRB.MINIMIZE)",
        "keywords": ["job", "operation", "machine", "processing time", "precedence", "makespan", "completion", "flowshop", "jobshop"],
        "dataset_scope": ["OptMathBench", "IndustryOR"],
        "errors": [
            ("PrecedenceMissing", "Operations within the same job are not ordered.", "Add start[next] >= start[current] + processing[current] for every job precedence arc."),
            ("OverlapMissing", "Two operations use the same machine at the same time.", "Add disjunctive no-overlap constraints with binary order variables for each machine conflict."),
            ("MakespanLink", "Makespan is minimized but not constrained to be at least every job completion.", "Add Cmax >= completion[o] for all terminal operations or all operations as appropriate."),
        ],
    },
    {
        "id": "or_aircraft_landing",
        "problem_type": "Scheduling and Staffing",
        "variant": "Time-window scheduling with separation penalties",
        "description": "Schedule events such as aircraft landings within time windows, with separation times and earliness/lateness penalties.",
        "model": "Use continuous start/landing times, penalty deviation variables, binary order variables for pairwise separation, and objective minimizing weighted penalties.",
        "code": "t=model.addVars(items, lb=0); early=model.addVars(items, lb=0); late=model.addVars(items, lb=0); model.addConstrs(t[i]+sep[i,j] <= t[j] + M*(1-y[i,j]) for i,j in pairs)",
        "keywords": ["aircraft", "landing", "time window", "separation", "earliness", "lateness", "penalty", "schedule"],
        "dataset_scope": ["OptMathBench"],
        "errors": [
            ("PairwiseOrder", "Separation is enforced in only one direction or not linked to ordering variables.", "For each pair, use binary order variables so either i before j or j before i holds."),
            ("PenaltyLinearization", "Early and late penalties are computed with absolute values directly.", "Use nonnegative early and late deviation variables tied to target time."),
            ("WindowBounds", "Earliest and latest times are treated as soft penalties instead of hard bounds.", "Add earliest <= t[i] <= latest when the window is mandatory."),
        ],
    },
    {
        "id": "or_assignment_matching",
        "problem_type": "Assignment and Matching",
        "variant": "Task assignment and matching",
        "description": "Assign workers, machines, jobs, or tasks using binary decisions with coverage, capacity, skill, or availability constraints.",
        "model": "Binary x[i,j]. Each task is assigned exactly once or at least once as stated. Each resource has capacity constraints. Skill restrictions force x[i,j] = 0 when infeasible.",
        "code": "x=model.addVars(workers,tasks,vtype=GRB.BINARY); model.addConstrs(x.sum('*',j)==1 for j in tasks); model.addConstrs(x.sum(i,'*')<=cap[i] for i in workers)",
        "keywords": ["assign", "assignment", "match", "worker", "task", "employee", "job", "project", "skill"],
        "dataset_scope": ["MAMO_Complex", "OptMathBench", "IndustryOR"],
        "errors": [
            ("BinaryDomain", "Assignment decisions are continuous instead of binary.", "Use GRB.BINARY for yes/no assignment variables."),
            ("CoverageCapacity", "Only task coverage or only worker capacity is modeled.", "Model both sides: task demand and resource capacity."),
            ("FeasibilityRestriction", "Assignments forbidden by skills or availability are still allowed.", "Set x[i,j] == 0 or omit variables for infeasible pairs."),
        ],
    },
    {
        "id": "or_facility_location",
        "problem_type": "Facility Location and Covering",
        "variant": "Facility opening and customer assignment",
        "description": "Decide which facilities to open and how to assign customers or demand to opened facilities.",
        "model": "Binary y[j] indicates opened facility. x[i,j] is assignment or shipped demand. Link x[i,j] to y[j]. Objective includes fixed opening cost plus service or transport cost.",
        "code": "y=model.addVars(facilities,vtype=GRB.BINARY); x=model.addVars(customers,facilities,lb=0); model.addConstrs(x[i,j] <= demand[i]*y[j] for i in customers for j in facilities)",
        "keywords": ["facility", "location", "open", "site", "warehouse", "center", "serve", "customer"],
        "dataset_scope": ["MAMO_Complex", "IndustryOR", "OptMathBench"],
        "errors": [
            ("OpenLink", "Demand is assigned to a closed facility.", "Add x[i,j] <= demand[i]*y[j] or binary x[i,j] <= y[j]."),
            ("FixedCost", "Facility opening fixed cost is omitted from the objective.", "Include fixed_cost[j]*y[j] whenever fixed costs are stated."),
            ("CoverageMissing", "Some customer demand can remain unserved without penalty.", "Add demand coverage constraints for every customer or area."),
        ],
    },
    {
        "id": "or_set_covering",
        "problem_type": "Facility Location and Covering",
        "variant": "Set cover and maximum coverage",
        "description": "Select sets, facilities, towers, or services to cover areas or requirements under budget or cardinality limits.",
        "model": "Binary y[j] selects a set/facility. Cover constraints require sum covering sets >= 1 for set cover. Maximum coverage may use covered-area variables z[i] linked to selected facilities.",
        "code": "y=model.addVars(sets,vtype=GRB.BINARY); z=model.addVars(areas,vtype=GRB.BINARY); model.addConstrs(z[i] <= quicksum(cover[j,i]*y[j] for j in sets) for i in areas)",
        "keywords": ["cover", "coverage", "tower", "area", "served", "budget", "set", "population"],
        "dataset_scope": ["OptMathBench", "IndustryOR"],
        "errors": [
            ("CoverageLink", "The objective counts covered areas without linking them to selected facilities.", "Use z[i] <= sum cover[j,i]*y[j] and maximize weighted z[i]."),
            ("BudgetVsCardinality", "A fixed number of facilities is used when the problem gives a budget, or vice versa.", "Use the stated budget or cardinality limit exactly."),
            ("AtLeastOne", "Set cover constraints use <= 1 rather than >= 1.", "To require coverage, use sum selected covering sets >= 1."),
        ],
    },
    {
        "id": "or_knapsack_portfolio",
        "problem_type": "Selection and Portfolio",
        "variant": "Knapsack, project selection, and portfolio allocation",
        "description": "Select items/projects/assets or allocate investment under budget, risk, weight, or capacity constraints.",
        "model": "Use binary variables for yes/no selection and continuous variables for divisible investment amounts. Add budget/capacity constraints and maximize value or return.",
        "code": "x=model.addVars(items,vtype=GRB.BINARY); model.addConstr(quicksum(weight[i]*x[i] for i in items) <= capacity); model.setObjective(quicksum(value[i]*x[i] for i in items), GRB.MAXIMIZE)",
        "keywords": ["select", "choose", "investment", "portfolio", "asset", "project", "knapsack", "budget", "risk", "return"],
        "dataset_scope": ["NL4OPT", "MAMO_Easy", "OptiBench", "IndustryOR"],
        "errors": [
            ("VariableType", "Binary selection and continuous investment are confused.", "Use binary for choose/not choose; use continuous for amount of money invested."),
            ("RiskConstraint", "Risk is put in the objective although the problem gives it as a limit.", "Treat explicit risk caps as constraints unless the objective asks to minimize risk."),
            ("BudgetEquality", "The full budget is forced to be used when only an upper limit is stated.", "Use <= unless all budget must be invested or spent."),
        ],
    },
    {
        "id": "or_price_revenue_nonlinear",
        "problem_type": "Nonlinear and Quadratic Optimization",
        "variant": "Price-demand revenue or profit optimization",
        "description": "Optimize price or quantity when demand changes with price, producing a quadratic revenue or profit expression.",
        "model": "Define a price or discount decision and a demand expression. Revenue is price*demand and may be quadratic. If decisions are discrete multiples, use integer variables.",
        "code": "k=model.addVar(lb=0, vtype=GRB.INTEGER); price=base_price-step*k; demand=base_demand+delta*k; model.setObjective(price*demand-fixed_cost, GRB.MAXIMIZE)",
        "keywords": ["price", "demand function", "revenue", "profit", "market research", "discount", "quadratic", "multiple"],
        "dataset_scope": ["OptiBench"],
        "errors": [
            ("DiscreteStep", "A price discount that must be a multiple is modeled as continuous.", "Use an integer step variable for discrete price changes."),
            ("ProfitVsRevenue", "Fixed or variable costs are ignored when the question asks for profit.", "Profit equals revenue minus stated costs."),
            ("LinearizationUnneeded", "The quadratic objective is incorrectly linearized or approximated.", "Gurobi can handle quadratic objectives; keep exact expression when convexity/MIQP is acceptable."),
        ],
    },
    {
        "id": "or_geometric_nonlinear",
        "problem_type": "Nonlinear and Quadratic Optimization",
        "variant": "Geometric area and dimension optimization",
        "description": "Optimize dimensions such as rectangle length and width under perimeter, material, or fencing constraints.",
        "model": "Variables are dimensions. Add resource constraints such as 2*w + l <= fencing. Objective may be area l*w, a quadratic expression.",
        "code": "length=model.addVar(lb=0); width=model.addVar(lb=0); model.addConstr(length+2*width <= fence); model.setObjective(length*width, GRB.MAXIMIZE)",
        "keywords": ["rectangle", "garden", "area", "perimeter", "fencing", "length", "width", "dimension"],
        "dataset_scope": ["OptiBench"],
        "errors": [
            ("GeometryFormula", "The wrong perimeter formula is used when one side is provided by a wall or house.", "Translate the physical layout carefully, such as length + 2*width for three-sided fencing."),
            ("ObjectiveExpression", "The objective optimizes perimeter instead of area.", "Use area = length*width when maximizing area."),
            ("NonlinearSupport", "The solver code treats the nonlinear area objective as invalid.", "Use Gurobi quadratic objective support for products of two variables where appropriate."),
        ],
    },
    {
        "id": "or_quadratic_auxiliary",
        "problem_type": "Nonlinear and Quadratic Optimization",
        "variant": "Quadratic objective with auxiliary variables",
        "description": "Optimization problems include quadratic costs, deviations, norms, or auxiliary variables for convex modeling.",
        "model": "Represent squared deviations directly in a quadratic objective or introduce auxiliary variables for piecewise/absolute terms. Link all auxiliary variables to primary decisions.",
        "code": "dev=model.addVars(items, lb=-GRB.INFINITY); model.addConstrs(dev[i] == expr[i]-target[i] for i in items); model.setObjective(quicksum(w[i]*dev[i]*dev[i] for i in items), GRB.MINIMIZE)",
        "keywords": ["quadratic", "squared", "deviation", "auxiliary", "penalty", "norm", "convex"],
        "dataset_scope": ["OptMathBench", "OptiBench"],
        "errors": [
            ("AuxiliaryUnlinked", "Auxiliary variables appear in the objective but are not linked to primary variables.", "Add equality constraints defining each auxiliary variable."),
            ("AbsoluteValue", "Absolute values are used directly in linear code without modeling.", "Use nonnegative positive and negative deviation variables or supported general constraints."),
            ("SenseMismatch", "Penalty expressions are maximized instead of minimized.", "Deviation, penalty, and norm objectives are normally minimized."),
        ],
    },
    {
        "id": "or_integer_binary_logic",
        "problem_type": "Modeling Hygiene",
        "variant": "Integer, binary, and logical constraints",
        "description": "Problems contain count decisions, if-then logic, either-or choices, or activation constraints.",
        "model": "Use integer variables for counts and binary variables for yes/no choices. Link conditional continuous quantities with big-M or indicator constraints.",
        "code": "y=model.addVar(vtype=GRB.BINARY); q=model.addVar(lb=0); model.addConstr(q <= M*y); model.addGenConstrIndicator(y, True, expr <= rhs)",
        "keywords": ["integer", "binary", "yes", "no", "if", "then", "either", "or", "activate", "number of"],
        "dataset_scope": ["All"],
        "errors": [
            ("SelfEqualityIntegrality", "Integrality is represented by meaningless constraints such as x == x.", "Set vtype=GRB.INTEGER or GRB.BINARY on the variable."),
            ("BigMTooSmall", "The big-M value cuts off feasible solutions.", "Choose M from a valid upper bound or use indicator constraints when possible."),
            ("LogicalDirection", "Only one direction of an if-then relation is modeled when equivalence is required.", "For if and only if, model both implications."),
        ],
    },
    {
        "id": "or_table_matrix_parsing",
        "problem_type": "Modeling Hygiene",
        "variant": "Table and matrix data parsing",
        "description": "Problems provide costs, capacities, distances, times, or compatibility data in tables or matrices inside the prompt.",
        "model": "Extract data into dictionaries or lists with stable indices. Ensure rows and columns match the entities named in the question.",
        "code": "cost={(i,j): table[i][j] for i in I for j in J}; x=model.addVars(I,J,lb=0); model.setObjective(quicksum(cost[i,j]*x[i,j] for i in I for j in J), GRB.MINIMIZE)",
        "keywords": ["table", "matrix", "data", "row", "column", "distance", "cost matrix", "compatibility"],
        "dataset_scope": ["IndustryOR", "MAMO_Complex", "OptMathBench"],
        "errors": [
            ("RowColumnSwap", "Rows and columns of a table are swapped in constraints or objective.", "Name row and column index sets explicitly and map each coefficient once."),
            ("MissingZeroArc", "Zero or missing entries are treated as available arcs when they mean no direct connection.", "If zero means no connection, exclude that arc or set its variable to zero."),
            ("TranscriptionError", "Large prompt tables are copied incorrectly into code.", "Use compact dictionaries/lists and verify dimensions before solving."),
        ],
    },
    {
        "id": "or_objective_status",
        "problem_type": "Modeling Hygiene",
        "variant": "Objective extraction and solver status",
        "description": "Generated solver code must return the requested objective value and handle infeasible or no-solution cases consistently.",
        "model": "After optimize, check status. Return model.ObjVal for optimal/feasible optimum. Normalize infeasible and no-best-solution labels consistently.",
        "code": "model.optimize(); print(model.ObjVal if model.status == GRB.OPTIMAL else 'No Best Solution')",
        "keywords": ["objective", "optimal", "solve", "result", "answer", "infeasible", "no best solution", "status"],
        "dataset_scope": ["All"],
        "errors": [
            ("WrongOutput", "The code prints a decision variable or status instead of the objective value.", "The benchmark usually evaluates the objective value, so print model.ObjVal."),
            ("NoSolutionAsZero", "Infeasible or failed runs are returned as 0.", "Return a normalized no-solution marker unless the optimal objective is truly zero."),
            ("TimeLimitStatus", "A time-limited run with incumbent is treated as exact optimum.", "Use optimal status for exact evaluation or clearly record feasible-but-not-proven status."),
        ],
    },
]


def parse_markdown_sections(text: str) -> dict[str, str]:
    """Split a seed file into its top-level ``# Name`` sections, ignoring ``#`` lines inside code fences."""
    sections: dict[str, str] = {}
    current = ""
    lines: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        header = re.match(r"^#\s+(.+?)\s*$", line) if not in_fence else None
        if header:
            if current:
                sections[current] = "\n".join(lines).strip()
            current = header.group(1).strip().lower()
            lines = []
        elif current:
            lines.append(line)
    if current:
        sections[current] = "\n".join(lines).strip()
    return sections


def load_seed_patterns(seed_dir: Path = SEED_DIR) -> list[dict]:
    """Step 1, GraphRAG Initialization: one seed modeling pattern per markdown file in ``seed_dir``.

    Each seed supplies the Description, Math Model, Code Snippet, Typical Error (with its Fix Hint),
    and Problem Type of one pattern, in the same record shape as ``PATTERNS``.
    """
    patterns = []
    for path in sorted(seed_dir.glob("*.md")):
        sections = parse_markdown_sections(path.read_text(encoding="utf-8-sig"))
        variant = re.sub(r"[_]+", " ", path.stem).strip()
        problem_type = sections.get("type", "").strip() or variant
        keywords = []
        for token in re.findall(r"[a-zA-Z]{4,}", f"{variant} {problem_type}".lower()):
            if token not in keywords:
                keywords.append(token)

        error_section = sections.get("typical error", "").strip()
        pairs = re.findall(r"\[Symptom\]\s*(.*?)\s*\[Fix Hint\]\s*(.*?)(?=\[Symptom\]|$)", error_section, flags=re.S)
        errors = [
            (f"{problem_type} modeling error", symptom.strip(), fix.strip())
            for symptom, fix in pairs
        ] or [(f"{problem_type} modeling error", error_section, "")]

        patterns.append({
            "id": "seed_" + re.sub(r"[^a-z0-9]+", "_", variant.lower()).strip("_"),
            "problem_type": problem_type,
            "variant": variant,
            "description": sections.get("description", ""),
            "model": sections.get("model", ""),
            "code": sections.get("code", ""),
            "keywords": keywords,
            "dataset_scope": [],
            "errors": errors,
        })
    if not patterns:
        raise ValueError(f"No seed patterns found in {seed_dir}")
    return patterns


def retrieval_text(pattern: dict, error: tuple[str, str, str]) -> str:
    error_type, typical_error, fix_hint = error
    return " ".join([
        pattern["problem_type"],
        pattern["variant"],
        pattern["description"],
        pattern["model"],
        "keywords:",
        " ".join(pattern["keywords"]),
        "datasets:",
        " ".join(pattern["dataset_scope"]),
        "error:",
        error_type,
        typical_error,
        "fix:",
        fix_hint,
    ])


def build_rag_rows(patterns: list[dict] | None = None, source_seed: str | None = None) -> list[dict]:
    patterns = PATTERNS if patterns is None else patterns
    rows = []
    idx = 1
    for pattern in patterns:
        for error_type, typical_error, fix_hint in pattern["errors"]:
            rows.append({
                "id": f"or_bench_rag_{idx:03d}",
                "variant_id": pattern["id"],
                "ProblemType": pattern["problem_type"],
                "Variant": pattern["variant"],
                "ProblemDescription": pattern["description"],
                "MathModel": pattern["model"],
                "CodeSnippet": pattern["code"],
                "ErrorType": error_type,
                "TypicalError": typical_error,
                "FixHint": fix_hint,
                "DatasetScope": ";".join(pattern["dataset_scope"]),
                "RetrievalText": retrieval_text(pattern, (error_type, typical_error, fix_hint)),
                "SourceSeed": source_seed or "Shared benchmark abstraction: NL4OPT, MAMO, IndustryOR, OptiBench, OptMathBench",
            })
            idx += 1
    return rows


def node_id(prefix: str, text: str) -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in text)
    slug = "_".join(part for part in slug.split("_") if part)
    return f"{prefix}_{slug[:90]}"


def add_node(nodes: list[dict], seen: set[str], node: dict) -> None:
    if node["id"] in seen:
        return
    seen.add(node["id"])
    nodes.append(node)


def add_edge(edges: list[dict], source: str, target: str, relation: str, weight: float = 1.0) -> None:
    edges.append({
        "id": f"e_{len(edges) + 1:04d}",
        "source": source,
        "target": target,
        "type": relation,
        "weight": weight,
    })


def build_graph(rows: list[dict], patterns: list[dict] | None = None, code_language: str = "python-gurobi") -> dict:
    nodes = []
    edges = []
    seen = set()
    patterns = PATTERNS if patterns is None else patterns
    pattern_by_id = {p["id"]: p for p in patterns}
    variant_to_type = {}

    for row in rows:
        pattern = pattern_by_id[row["variant_id"]]
        pt = row["ProblemType"]
        variant = row["Variant"]
        error_type = row["ErrorType"]

        pt_id = node_id("pt", pt)
        variant_id = node_id("var", row["variant_id"])
        desc_id = node_id("desc", row["variant_id"])
        model_id = node_id("model", row["variant_id"])
        code_id = node_id("code", row["variant_id"])
        err_id = node_id("err", f"{row['variant_id']}_{error_type}")
        fix_id = node_id("fix", f"{row['variant_id']}_{error_type}")

        variant_to_type[variant_id] = pt_id

        add_node(nodes, seen, {"id": pt_id, "type": "ProblemType", "name": pt})
        add_node(nodes, seen, {
            "id": variant_id,
            "type": "Variant",
            "name": variant,
            "problem_type": pt,
            "keywords": pattern["keywords"],
            "dataset_scope": pattern["dataset_scope"],
        })
        add_node(nodes, seen, {"id": desc_id, "type": "ProblemDescription", "name": f"{variant} description", "text": row["ProblemDescription"]})
        add_node(nodes, seen, {"id": model_id, "type": "MathModel", "name": f"{variant} model", "text": row["MathModel"]})
        add_node(nodes, seen, {"id": code_id, "type": "CodeSnippet", "name": f"{variant} code skeleton", "language": code_language, "snippet": row["CodeSnippet"]})
        add_node(nodes, seen, {"id": err_id, "type": "TypicalError", "name": error_type, "text": row["TypicalError"]})
        add_node(nodes, seen, {"id": fix_id, "type": "FixHint", "name": f"{error_type} fix", "text": row["FixHint"]})

        add_edge(edges, pt_id, variant_id, "has_variant")
        add_edge(edges, variant_id, desc_id, "has_description")
        add_edge(edges, desc_id, model_id, "formulated_as")
        add_edge(edges, model_id, code_id, "implemented_by")
        add_edge(edges, model_id, err_id, "prone_to", 0.85)
        add_edge(edges, err_id, fix_id, "fix_with", 0.95)
        add_edge(edges, fix_id, code_id, "implemented_by", 0.7)

    variant_nodes = [n for n in nodes if n["type"] == "Variant"]
    for left, right in combinations(variant_nodes, 2):
        left_words = set(left.get("keywords", []))
        right_words = set(right.get("keywords", []))
        overlap = len(left_words & right_words)
        same_type = variant_to_type[left["id"]] == variant_to_type[right["id"]]
        shared_scope = set(left.get("dataset_scope", [])) & set(right.get("dataset_scope", []))
        if same_type or overlap >= 2 or (overlap >= 1 and len(shared_scope) >= 2):
            weight = 0.72 if same_type else 0.42 + 0.04 * overlap + 0.02 * len(shared_scope)
            add_edge(edges, left["id"], right["id"], "similar_to", round(min(weight, 0.88), 3))
            add_edge(edges, right["id"], left["id"], "similar_to", round(min(weight, 0.88), 3))

    return {
        "meta": {
            "name": "OR-Benchmark-GraphRAG",
            "version": "2.0.0",
            "description": "A benchmark-oriented graph of OR modeling patterns, code skeletons, typical errors, and fix hints for NL4OPT, MAMO, IndustryOR, OptiBench, and OptMathBench.",
            "source_rag": RAG_FILENAME,
            "pattern_count": len(patterns),
            "rag_row_count": len(rows),
            "node_count": len(nodes),
            "edge_count": len(edges),
            "node_types": ["ProblemType", "Variant", "ProblemDescription", "MathModel", "CodeSnippet", "TypicalError", "FixHint"],
            "edge_types": ["has_variant", "has_description", "formulated_as", "implemented_by", "prone_to", "fix_with", "similar_to"],
            "datasets_inspected": ["NL4OPT_214.csv", "MAMO_EasyLP_fixed.csv", "MAMO_ComplexLP_fixed.csv", "IndustryOR.csv", "OptiBench.json", "OptMATH_Bench.json"],
        },
        "nodes": nodes,
        "edges": edges,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a static graph and knowledge cards from curated patterns.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the generated artifacts")
    parser.add_argument(
        "--from-seeds", action="store_true",
        help=f"Build the initial GraphRAG from the seed patterns in {SEED_DIR.name}/ instead of the curated patterns",
    )
    args = parser.parse_args()
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.exit(2, f"Cannot create build directory: {exc}\n")
    rag_output = args.output_dir / RAG_FILENAME
    graph_output = args.output_dir / (SEED_GRAPH_FILENAME if args.from_seeds else GRAPH_FILENAME)

    if args.from_seeds:
        patterns = load_seed_patterns()
        rows = build_rag_rows(patterns, source_seed="markdown_seeds")
        graph = build_graph(rows, patterns, code_language="python-pulp")
    else:
        patterns = PATTERNS
        rows = build_rag_rows()
        graph = build_graph(rows)
    with rag_output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    graph_output.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote RAG: {rag_output}")
    print(f"Wrote graph: {graph_output}")
    print(f"patterns={len(patterns)} rag_rows={len(rows)} graph_nodes={graph['meta']['node_count']} graph_edges={graph['meta']['edge_count']}")


if __name__ == "__main__":
    main()
