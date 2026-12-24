"""Prompt profiles.

`benchmark` is the original prompt text. `generic` removes every rule written for a named benchmark
(NL4OPT, MAMO Easy, OptMathBench). Reporting both separates what the method contributes from what
benchmark-specific conventions contribute.
"""

import re

PROFILES = ("benchmark", "generic")
BENCHMARK_NAMES = re.compile(r"NL4OPT|MAMO|OptMathBench|IndustryOR|OptiBench|benchmark", re.IGNORECASE)
RULE_START = re.compile(r"^(?:\d+[a-z]?\.\s|- )")

# Rules whose content is general and only the wording names a benchmark.
NEUTRAL_WORDING = (
    (" problems common in OptMathBench,", " problems,"),
    ("23. Target-value rule for benchmark datasets:", "23. Target-value rule:"),
)


def apply_profile(prompt, profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown prompt profile {profile!r}; choose one of {', '.join(PROFILES)}")
    if profile == "benchmark":
        return prompt
    for old, new in NEUTRAL_WORDING:
        prompt = prompt.replace(old, new)

    # A top-level rule owns the indented lines below it.
    blocks, current = [], []
    for line in prompt.splitlines():
        if RULE_START.match(line) or not line.strip():
            blocks.append(current)
            current = []
        current.append(line)
    blocks.append(current)

    kept = []
    for block in blocks:
        if not block:
            continue
        if BENCHMARK_NAMES.search(block[0]):
            continue                                   # the rule itself is about a benchmark
        kept += [line for line in block if not BENCHMARK_NAMES.search(line)]
    return "\n".join(kept)
