#!/usr/bin/env python3
"""Find tests whose assertions are all satisfiable by a degenerate result.

The recurring defect in this workspace is not a wrong number, it is a check that
cannot fail. `deep-snn-scaling`'s gradient ceiling sat at chance for months while
its only training test asserted `is_finite()` and `(0.0..=1.0).contains(..)` —
both true of a constant predictor.

This is a heuristic, not a proof. It is **calibrated against that known
instance** and refuses to report anything if it stops detecting it, so a
regex that quietly stops matching is a failure rather than a clean run.

Usage:  python3 scripts/find_weak_checks.py [--root .]
Exit 0 always: this is a review aid, not a gate. Weak assertions are sometimes
correct (robustness and smoke tests). Read the list, do not obey it.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import re
import sys

# Assertions a degenerate run satisfies.
WEAK = re.compile(
    r"is_finite\(\)"
    r"|\(\s*[\d.]+\s*\.\.=?\s*[\d.]+\s*\)\.contains\("
    r"|\.is_ok\(\)"
    r"|\.is_some\(\)"
    r"|!\s*[\w.]+\.is_empty\(\)"
    r"|\.len\(\)\s*[><=]"
)
# Assertions that pin a value, a real threshold, or exact bits.
STRONG = re.compile(
    r"assert_eq!|assert_ne!|to_bits\(\)"
    r"|chance|floor|ATOL|epsilon|EPS"
    r"|abs\(\)\s*<"
    r"|[><]=?\s*0\.[1-9]"
    r"|is_err\(\)"
)

# `assert_eq!` on a length or a count is an assertion about a length, however it
# is spelled. STRONG matches any `assert_eq!`, so before 2026-08-22 a test whose
# sole assertion was `assert_eq!(sig.len(), 4)` was classified as pinning a value
# and skipped -- even though `.len() == 4` on the next line would have been
# caught. `binn-learn/src/credit.rs`'s
# `multi_channel_neuromodulator_computes_combined_signal` is exactly that: its
# only check is a length the function sets structurally, so it passes if
# `compute_signal` returns all zeros.
LENGTH_EQ = re.compile(r"assert_eq!\s*\(\s*[^,]*\.len\(\)\s*,")

# Two operands that differ only in their numeric literals. `assert_eq!(m.for_post(999),
# m.for_post(0))` is true for any function that ignores that argument -- which
# `Modulators::for_post` does, by taking `_post`. This is reported per assertion
# rather than per test, because the containing test is often fine: that one also
# pins a real value on the line above.
NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
ASSERT_EQ_ARGS = re.compile(r"assert_eq!\s*\((.+)\)\s*;?\s*$")

# Each detector is calibrated against a fixture carried here, not against a live
# test in the repository.
#
# It used to name three real tests. That coupled the tool to the repository's
# defect inventory the wrong way round: on 2026-08-23 two of those tests were
# strengthened - which is the outcome this scanner exists to cause - and the
# scanner responded with CALIBRATION FAILED and refused to report. A tool that
# breaks when you fix what it found teaches you to stop fixing things.
#
# The fixtures below can never be "fixed away", so calibration stays meaningful
# for as long as the detectors do. Each is deliberately the weakest form of its
# own shape.
CALIBRATION_FIXTURE = """
    #[test]
    fn calibration_no_strong_assertion() {
        let r = thing_under_test();
        assert!(r.value.is_finite());
        assert!((0.0..=1.0).contains(&r.value));
    }

    #[test]
    fn calibration_length_only() {
        let out = thing_under_test();
        assert_eq!(out.len(), 4);
    }

    #[test]
    fn calibration_tautological_eq() {
        let m = thing_under_test();
        assert_eq!(m.for_post(999), m.for_post(0));
    }

    #[test]
    fn calibration_loop_over_possibly_empty() {
        let out = thing_under_test();
        for item in &out {
            assert!(item.value > 0.5);
        }
    }
"""
#: Not a real path. Anything attributed to it is dropped before reporting.
CALIBRATION_FIXTURE_PATH = "<calibration fixture>"
CALIBRATION_CASE = "calibration_no_strong_assertion"
LENGTH_CALIBRATION = "calibration_length_only"
TAUTOLOGY_CALIBRATION = "calibration_tautological_eq"
EMPTY_LOOP_CALIBRATION = "calibration_loop_over_possibly_empty"
UNBACKED_VALIDITY_CALIBRATION = "calibration_unbacked_validity_call"

PYTHON_CALIBRATION_FIXTURE = """
def calibration_unbacked_validity_call(cell):
    return validity_problems(cell)
"""

UNBACKED_VALIDITY_SKIP_FILES = {
    "cell_validity.py",
    "campaign_plan_loader.py",
    "find_weak_checks.py",
}

#: A `for` head whose iterable is a range between integer literals or
#: SCREAMING_CASE constants. Those run a known number of times, so an assertion
#: inside one cannot vanish. Everything else iterates something sized at
#: runtime -- a `Vec`, an iterator, a `zip` -- and can run zero times.
STATIC_RANGE = re.compile(
    r"^\s*for\s+.+?\s+in\s+"
    r"-?\d+\w*\s*\.\.=?\s*(?:-?\d+\w*|[A-Z][A-Z0-9_]*)\s*\{")
FOR_HEAD = re.compile(r"^\s*for\s+.+?\s+in\s+(?P<iter>.+?)\s*\{\s*$")
#: Iterables whose size is fixed at compile time, so the loop always runs.
#: An array or slice literal written in the test (`[a, b, c]`), and a
#: SCREAMING_CASE constant or associated const (`MatchedArm::ALL`,
#: `TEMPORAL_DIFFICULTIES`) -- the first version of this detector had neither
#: exclusion and reported 73 findings, almost all of them these. A scanner that
#: reports everything is read as reporting nothing.
STATIC_ITERABLE = re.compile(
    r"^&?(?:\[.*\]|(?:[A-Za-z_]\w*::)*[A-Z][A-Z0-9_]*)"
    r"(?:\.iter\(\)|\.into_iter\(\)|\.copied\(\)|\.enumerate\(\))*$")
#: An assertion that establishes the collection is not empty. Any one of these
#: anywhere in the body discharges the finding, because the loop below it is
#: then known to run.
NON_EMPTY_GUARD = re.compile(
    r"assert[\w!]*\s*\(.*(?:\.len\(\)|is_empty|\.count\(\)|\.contains\()")


def assertions_only_run_if_something_is_there(body: str) -> bool:
    """True when every assertion sits inside a runtime-sized loop, unguarded.

    The shape `find_weak_checks` could not see, and the one the audit register
    names as five of the SHD instrument's ten defects: code that reports success
    while measuring nothing. An empty `Vec` makes every assertion below it
    disappear and the test still prints `ok`.

    A single assertion on a length, a count or an emptiness -- anywhere in the
    body -- discharges it, because the loop is then known to run.
    """
    lines = body.splitlines()
    if any(NON_EMPTY_GUARD.search(line) for line in lines):
        return False
    depth, dynamic_loop_depths, asserts, guarded = 0, [], 0, 0
    for line in lines:
        stripped = line.strip()
        head = FOR_HEAD.match(line)
        if (head and not STATIC_RANGE.match(line)
                and not STATIC_ITERABLE.match(head.group("iter").strip())):
            dynamic_loop_depths.append(depth)
        if "assert" in stripped:
            asserts += 1
            if dynamic_loop_depths:
                guarded += 1
        depth += line.count("{") - line.count("}")
        while dynamic_loop_depths and depth <= dynamic_loop_depths[-1]:
            dynamic_loop_depths.pop()
    return asserts > 0 and asserts == guarded


def split_two_args(text: str) -> tuple[str, str] | None:
    """Split `a, b` at the top-level comma, respecting nesting and strings."""
    depth = 0
    in_string = False
    for i, ch in enumerate(text):
        if ch == '"' and (i == 0 or text[i - 1] != "\\"):
            in_string = not in_string
        elif not in_string:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == "," and depth == 0:
                return text[:i].strip(), text[i + 1 :].strip()
    return None


def is_tautological_eq(line: str) -> bool:
    """Do both operands of an `assert_eq!` normalise to the same expression?

    Numeric literals are erased before comparing, so a call made twice with
    different constants collapses to one expression. That is not proof the
    assertion is vacuous -- a function may genuinely depend on the argument --
    but it is a shape worth a human look, and it is invisible to every other
    pattern here.
    """
    match = ASSERT_EQ_ARGS.search(line.strip())
    if not match:
        return False
    args = split_two_args(match.group(1))
    if not args:
        return False
    left, right = (NUMBER.sub("N", a) for a in args)
    return left == right and left != "" and "N" in left


def test_bodies(text: str):
    # Doc comments and further attributes may sit between `#[test]` and `fn`;
    # an earlier version of this pattern required them to be adjacent and
    # silently stopped matching the calibration case the moment one was
    # documented. That is the failure this scanner exists to find, so it is not
    # allowed to have it.
    header = re.compile(
        r"#\[test\][^\n]*\n"
        r"(?:\s*(?://[^\n]*|#\[[^\]]*\])\n)*"
        r"\s*(?:async\s+)?fn\s+(\w+)\s*\([^)]*\)\s*(?:->[^{]*)?\{"
    )
    for match in header.finditer(text):
        start, depth, i = match.end(), 1, match.end()
        while i < len(text) and depth:
            depth += (text[i] == "{") - (text[i] == "}")
            i += 1
        yield match.group(1), text[start:i]


#: Directories that hold build output, vendored patches or scratch copies of the
#: tree. Scanning `.tmp/` and `paper/build/` (supplement staging) reported every
#: finding two or three times and tied any baseline to scratch state.
SKIPPED_DIRS = {"target", "patches", ".tmp"}
SKIPPED_PREFIXES = ("paper/build/",)

DEFAULT_BASELINE = pathlib.Path(__file__).resolve().parent / "weak_checks_baseline.txt"


def unbacked_validity_calls_in_source(source: str, rel_path: str) -> list[tuple[str, str, str]]:
    """Find calls to `validity_problems(...)` that omit a plan `spec`.

    Calling `validity_problems(cell)` without `spec` (or with `spec=None`)
    skips every plan-agreement check. Only explicit `legacy_no_plan=True`
    opt-in for archived pre-plan corpora or a non-None `spec` argument
    satisfies this check.
    """
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        return []

    findings: list[tuple[str, str, str]] = []

    def is_none_literal(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and node.value is None

    def is_true_literal(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and node.value is True

    def visit(node: ast.AST, scope: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = node.name
        elif isinstance(node, ast.Call):
            callee = node.func
            is_vp = (
                (isinstance(callee, ast.Name) and callee.id == "validity_problems")
                or (isinstance(callee, ast.Attribute) and callee.attr == "validity_problems")
            )
            if is_vp:
                has_pos_spec = len(node.args) >= 2 and not is_none_literal(node.args[1])
                has_kw_spec = any(
                    kw.arg == "spec" and not is_none_literal(kw.value)
                    for kw in node.keywords
                )
                has_legacy_opt_in = any(
                    kw.arg == "legacy_no_plan" and is_true_literal(kw.value)
                    for kw in node.keywords
                )
                if not (has_pos_spec or has_kw_spec or has_legacy_opt_in):
                    call_text = ast.unparse(node) if hasattr(ast, "unparse") else "validity_problems(...)"
                    findings.append((rel_path, scope, call_text))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, "<module>")
    return findings


def finding_keys(rows, tautologies, empty_loops, unbacked_validity=()) -> set[str]:
    """Stable identities for findings: kind, file and test name -- never a line
    number, so moving a test does not invalidate its entry. A tautology also
    carries its assertion text, so a second one added to an already-baselined
    test is a new finding rather than riding on the old entry."""
    keys = {f"weak\t{path}::{name}" for path, name, _ in rows}
    keys |= {f"empty-loop\t{path}::{name}" for path, name, _ in empty_loops}
    keys |= {f"tautology\t{path}::{name}\t{' '.join(assertion.split())}"
             for path, name, assertion in tautologies}
    keys |= {f"unbacked-validity\t{path}::{name}\t{' '.join(call_text.split())}"
             for path, name, call_text in unbacked_validity}
    return keys


def read_baseline(path: pathlib.Path) -> set[str] | None:
    if not path.is_file():
        return None
    return {line for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")}


BASELINE_HEADER = (
    "# Findings of scripts/find_weak_checks.py that have been READ and accepted\n"
    "# (robustness and smoke tests). `--strict` fails on a finding not listed\n"
    "# here and on a listed finding that no longer exists. Regenerate with\n"
    "#   python3 scripts/find_weak_checks.py --write-baseline\n"
    "# and review the diff: a new line here is a weak check you are accepting.\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--strict", action="store_true",
                        help="exit 1 on a finding absent from the baseline, or "
                             "a baseline entry with no finding")
    parser.add_argument("--baseline", type=pathlib.Path, default=DEFAULT_BASELINE)
    parser.add_argument("--write-baseline", action="store_true",
                        help="record the current findings as the baseline")
    args = parser.parse_args()

    def weak(assertion: str) -> bool:
        return bool(WEAK.search(assertion) or LENGTH_EQ.search(assertion))

    def strong(assertion: str) -> bool:
        # A length equality is weak evidence however it is spelled, so it must
        # not short-circuit the test to STRONG.
        if LENGTH_EQ.search(assertion):
            return False
        return bool(STRONG.search(assertion))

    rows, tautologies, empty_loops, unbacked_validity = [], [], [], []
    seen = {CALIBRATION_CASE: False, LENGTH_CALIBRATION: False,
            TAUTOLOGY_CALIBRATION: False, EMPTY_LOOP_CALIBRATION: False,
            UNBACKED_VALIDITY_CALIBRATION: False}

    def sources():
        """The fixture first, then the tree. The fixture is not a real path, so
        anything it contributes to `rows` or `tautologies` is dropped below."""
        yield CALIBRATION_FIXTURE_PATH, CALIBRATION_FIXTURE
        root = pathlib.Path(args.root)
        for path in sorted(root.rglob("*.rs")):
            rel = path.relative_to(root)
            if (set(rel.parts) & SKIPPED_DIRS
                    or rel.as_posix().startswith(SKIPPED_PREFIXES)):
                continue
            yield rel.as_posix(), path.read_text(errors="replace")

    for path, text in sources():
        for name, body in test_bodies(text):
            asserts = [line.strip() for line in body.splitlines() if "assert" in line]
            for assertion in asserts:
                if is_tautological_eq(assertion):
                    tautologies.append((path, name, assertion))
                    if name in seen:
                        seen[name] = True
            if assertions_only_run_if_something_is_there(body):
                empty_loops.append((path, name, len(asserts)))
                if name in seen:
                    seen[name] = True
            if not asserts or any(strong(a) for a in asserts):
                continue
            if all(weak(a) for a in asserts):
                rows.append((path, name, len(asserts)))
                if name in seen:
                    seen[name] = True

    # Python AST check: production scripts must not call `validity_problems`
    # without a plan `spec` (unless explicitly opting in with `legacy_no_plan=True`).
    def python_sources():
        yield CALIBRATION_FIXTURE_PATH, PYTHON_CALIBRATION_FIXTURE
        root = pathlib.Path(args.root)
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(root)
            if (set(rel.parts) & SKIPPED_DIRS
                    or rel.as_posix().startswith(SKIPPED_PREFIXES)):
                continue
            if path.name in UNBACKED_VALIDITY_SKIP_FILES:
                continue
            if path.name.startswith("test_") or path.name.endswith("_test.py"):
                continue
            yield rel.as_posix(), path.read_text(errors="replace")

    for path, text in python_sources():
        for finding in unbacked_validity_calls_in_source(text, path):
            unbacked_validity.append(finding)
            if finding[1] in seen:
                seen[finding[1]] = True

    # The fixture is calibration, not a finding.
    rows = [r for r in rows if r[0] != CALIBRATION_FIXTURE_PATH]
    tautologies = [t for t in tautologies if t[0] != CALIBRATION_FIXTURE_PATH]
    empty_loops = [e for e in empty_loops if e[0] != CALIBRATION_FIXTURE_PATH]
    unbacked_validity = [u for u in unbacked_validity if u[0] != CALIBRATION_FIXTURE_PATH]

    missed = [case for case, found in seen.items() if not found]
    if missed:
        print(
            f"CALIBRATION FAILED: {missed} not detected.\n"
            "A detector no longer catches the instance it was built for, so its\n"
            "output is not evidence of anything. Fix the patterns before reading on.",
            file=sys.stderr,
        )
        # Exit 2, not 0. `record_checks.sh` gives this a gate slot, and exit 0
        # there means "passed" — so the one state this tool defines as "my
        # output means nothing" was reported as a clean run, under a heading
        # that reads "checks that cannot fail". Findings still exit 0: this is
        # a review aid, and only a broken *detector* is a failure.
        return 2

    print(f"calibration ok ({len(seen)} detectors, each found its own instance)")
    current = finding_keys(rows, tautologies, empty_loops, unbacked_validity)

    if args.write_baseline:
        args.baseline.write_text(BASELINE_HEADER + "".join(
            f"{key}\n" for key in sorted(current)))
        print(f"wrote {len(current)} finding(s) to {args.baseline}")
        return 0

    if args.strict:
        accepted = read_baseline(args.baseline)
        if accepted is None:
            # A check that could not run must not read as one that passed.
            print(f"FAIL: baseline {args.baseline} is missing, so the findings "
                  "cannot be compared. Run with --write-baseline, read the "
                  "list, and commit it.")
            return 1
        new, stale = sorted(current - accepted), sorted(accepted - current)
        if new:
            print(f"\nNEW: {len(new)} finding(s) not in the baseline - each is a "
                  "check a degenerate result would satisfy:\n")
            for key in new:
                print(f"  {key.replace(chr(9), '  ')}")
        if stale:
            print(f"\nSTALE: {len(stale)} baseline entr(ies) with no matching "
                  "finding (fixed, renamed or deleted). Remove them with "
                  "--write-baseline so the baseline cannot shield a future "
                  "regression:\n")
            for key in stale:
                print(f"  {key.replace(chr(9), '  ')}")
        if new or stale:
            return 1
        print(f"strict: {len(current)} finding(s), all in the baseline "
              f"({len(accepted)} entries, none stale).")
        return 0

    if tautologies:
        print(f"\n{len(tautologies)} assertion(s) whose two sides differ only in a "
              f"numeric literal:\n")
        for path, name, assertion in tautologies:
            print(f"  {path}::{name}")
            print(f"      {assertion}")
        print("\nEach is true for any implementation that ignores that argument.")
    print(f"\n{len(rows)} test(s) whose assertions a degenerate result would satisfy:\n")
    for path, name, count in rows:
        print(f"  {path}::{name}  ({count} assertion(s))")
    if empty_loops:
        print(f"\n{len(empty_loops)} test(s) whose assertions ALL sit inside a "
              f"runtime-sized loop, with nothing asserting it is non-empty:\n")
        for path, name, count in empty_loops:
            print(f"  {path}::{name}  ({count} assertion(s))")
        print("\nAn empty collection makes every one of those assertions disappear "
              "and the\ntest still prints `ok`. One assertion on a length, a count "
              "or an emptiness\nanywhere in the body is enough to discharge it.")
    if unbacked_validity:
        print(f"\n{len(unbacked_validity)} production call(s) to validity_problems() "
              f"without a plan spec:\n")
        for path, name, call_text in unbacked_validity:
            print(f"  {path}::{name}")
            print(f"      {call_text}")
    print("\nNot all of these are defects - robustness and smoke tests belong here.")
    print("The question for each is: would this pass if the thing under test did nothing?")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
