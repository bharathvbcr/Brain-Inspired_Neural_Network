"""Tests for the AWS campaign tooling — the code that produced every cell.

`scripts/aws/` planned, scheduled, ran, collected and analysed 720 cells, and
every number in the attention campaign came through it. Until 2026-08-22 it had
**no tests at all**: the layer that generates the evidence had no check on itself,
which is the same shape of gap as a gradient reference nobody verified learns.

The tests that matter most here are the negative ones. Most of this file is about
what the tooling must still **refuse**: a plan whose ids disagree with their own
specs, a duplicated cell, a reused control that drifted on disk, a campaign whose
binary changed mid-flight, and a degenerate cell presented as a measurement.

Run: python3 scripts/test_campaign_tooling.py
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import types
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "aws"))
# `cell_validity` lives in `scripts/`, not `scripts/aws/`. Without this the
# gate tests below error on import when this module is run on its own, and
# pass when it is run beside any module that happens to import an analyser
# -- which is how the omission survived: the suite was never run alone.
sys.path.insert(0, str(ROOT / "scripts"))

import plan_cells  # noqa: E402
from plan_cells import cell, estimated_seconds  # noqa: E402


class PlanIdentityTest(unittest.TestCase):
    """A cell's id is its only record of which seed produced it.

    The emitted cell JSON carries every parameter **except the seed** — the seed
    lives only in the filename. So every paired statistic in the campaign
    ("positive in 12 of 12 seeds", M-1's per-seed deltas) rests on the id
    encoding its own spec. Nothing inside a cell file can confirm that, which is
    why it is pinned here instead.
    """

    def all_planned(self):
        for name, generator in plan_cells.WAVES.items():
            for spec in generator():
                yield name, spec

    def test_every_id_encodes_its_own_seed(self):
        for name, spec in self.all_planned():
            found = re.search(r"__s(\d+)$", spec["id"])
            self.assertIsNotNone(found, f"{name}: id has no seed suffix: {spec['id']}")
            self.assertEqual(
                int(found.group(1)), spec["seed"],
                f"{name}: id says seed {found.group(1)}, spec says {spec['seed']}",
            )

    def test_every_id_encodes_its_own_width_and_budget(self):
        for name, spec in self.all_planned():
            for field, pattern in (("hidden", r"__h(\d+)__"), ("epochs", r"__e(\d+)__")):
                found = re.search(pattern, spec["id"])
                self.assertIsNotNone(found, f"{name}: id lacks {field}: {spec['id']}")
                self.assertEqual(int(found.group(1)), spec[field],
                                 f"{name}: id/{field} disagree in {spec['id']}")

    def test_every_id_encodes_its_contract_and_geometry(self):
        for name, spec in self.all_planned():
            self.assertIn(spec["contract"], spec["id"], f"{name}: {spec['id']}")
            self.assertIn(spec["geometry"], spec["id"], f"{name}: {spec['id']}")

    def test_ids_are_unique_within_every_wave(self):
        for name, generator in plan_cells.WAVES.items():
            ids = [c["id"] for c in generator()]
            self.assertEqual(len(ids), len(set(ids)), f"{name} plans a duplicate id")

    def test_attention_cells_say_so_in_their_id(self):
        """A d32/L4 cell and a rate-only cell must never share an id."""
        for name, spec in self.all_planned():
            if spec["attn_dim"] is not None:
                self.assertIn(f"d{spec['attn_dim']}l{spec['attn_layers']}", spec["id"])
            else:
                self.assertIsNone(re.search(r"__d\d+l\d+", spec["id"]),
                                  f"{name}: rate-only cell carries an attention tag")

    def test_a_shuffled_cell_is_never_confusable_with_an_intact_one(self):
        intact = cell("t", "ff+fixed+attn", 128, 400, 5170001, attn_dim=32, attn_layers=4)
        shuffled = cell("t", "ff+fixed+attn", 128, 400, 5170001,
                        attn_dim=32, attn_layers=4, temporal="bin-shuffled")
        self.assertNotEqual(intact["id"], shuffled["id"])
        self.assertIn("bin-shuffled", shuffled["id"])
        # The shuffle needs its own seed; the intact arm must not carry one, or
        # the two would differ in state the id does not describe.
        self.assertIsNotNone(shuffled["temporal_seed"])
        self.assertIsNone(intact["temporal_seed"])



class Wave29SeedBlockTest(unittest.TestCase):
    """Rule 9.3, pinned on both sides of the refusal.

    Wave 28 registered a two-sided band for a one-sided question, and reported
    NOT MET on the outcome nobody had named. Wave 29 replaces the bar, and the
    replacement may only be read on cells that did not motivate it.

    `analyse_wave29.py` enforces that by rejecting `5170001`-`5170012` by VALUE,
    so a re-tagged wave-28 cell cannot enter the analysis. That refusal is only
    half a guarantee: it stops wave-28 cells being *read*, and does nothing to
    stop wave 29 being *planned* onto the same block, which would produce cells
    that are legitimately wave 29's and are silently dropped by their own
    analyser. These tests are the other half.
    """

    def test_wave_29_shares_no_seed_with_any_earlier_wave(self):
        w29 = {c["seed"] for c in plan_cells.wave29_the_asymmetry_has_its_own_bar()}
        earlier = set()
        for name, generator in plan_cells.WAVES.items():
            if name == "w29":
                continue
            earlier |= {c["seed"] for c in generator()}
        overlap = w29 & earlier
        self.assertEqual(
            overlap, set(),
            f"wave 29 plans {len(overlap)} seed(s) an earlier wave already used: "
            f"{sorted(overlap)[:5]}. Rule 9.3 forbids reading the replacement bar "
            f"on the cells that motivated it.")

    def test_the_planner_and_the_analyser_agree_on_the_block(self):
        """A plan the analyser silently drops is worse than a plan it refuses."""
        sys.path.insert(0, str(ROOT / "scripts" / "aws"))
        import analyse_wave29
        planned = {c["seed"] for c in plan_cells.wave29_the_asymmetry_has_its_own_bar()}
        self.assertEqual(
            planned, set(analyse_wave29.REGISTERED_SEEDS),
            "plan_cells and analyse_wave29 disagree about wave 29's seed block; "
            "every cell outside the analyser's block is compute spent on a cell "
            "that will be dropped as `seed outside this wave's registered block`")
        self.assertEqual(
            planned & set(analyse_wave29.FORBIDDEN_SEEDS), set(),
            "wave 29 plans a seed its own analyser rejects by value")

    def test_the_wave_is_the_forty_eight_cells_its_stopping_rule_names(self):
        """Section 6 of the registration: 48 cells, and rungs are not added."""
        cells = plan_cells.wave29_the_asymmetry_has_its_own_bar()
        self.assertEqual(len(cells), 48, "the registered wave is 48 cells")
        shape = collections.Counter((c["arm"], c["temporal"]) for c in cells)
        self.assertEqual(
            dict(shape),
            {("ff+fixed", "intact"): 12,
             ("ff+fixed", "spike-dropout-p90"): 12,
             ("ff+fixed+attn", "intact"): 12,
             ("ff+fixed+attn", "spike-dropout-p90"): 12},
            "the registered shape is {intact, p90} x {rate, attn} x 12 seeds")

    def test_the_platform_gate_is_pinned_to_the_corpus_it_cites(self):
        """The gate hard-codes the fleet mean so a moving corpus cannot shift it
        underneath the amendment. That is only safe while the two agree."""
        sys.path.insert(0, str(ROOT / "scripts" / "aws"))
        import check_wave29_platform as gate
        corpus = ROOT / "results/shd_attention_campaign_v3"
        accuracies = []
        for path in corpus.glob(
                "w26pos__ff-fixed__h128__e400__published-2ms__adjacent-sum-5__s*.json"):
            cell_json = json.loads(path.read_text())
            if (cell_json.get("temporal_condition") or "intact") == "intact":
                accuracies.append(cell_json["accuracy"])
        self.assertGreaterEqual(len(accuracies), 12,
                                "the fleet baseline the gate cites is not on disk")
        observed = statistics.fmean(accuracies)
        self.assertAlmostEqual(
            observed, gate.FLEET_INTACT_MEAN, places=4,
            msg=f"check_wave29_platform.FLEET_INTACT_MEAN is "
                f"{gate.FLEET_INTACT_MEAN} but the {len(accuracies)} w26pos "
                f"intact cells now mean {observed:.4f}. The amendment registered "
                f"the first number; correct the corpus or re-register the gate.")


class SchedulingCostTest(unittest.TestCase):
    """`estimated_seconds` only orders the queue, but a sign error there buries
    the decision-relevant wave behind the expensive one — which has happened once
    already (wave 6 at plan index 336 of 468)."""

    def base(self, **kw):
        return cell("t", "ff+fixed+attn", 128, 400, 5170001,
                    attn_dim=32, attn_layers=4, **kw)

    def test_cost_rises_with_every_cost_driver(self):
        ref = estimated_seconds(self.base())
        self.assertGreater(
            estimated_seconds(cell("t", "ff+fixed+attn", 128, 800, 5170001,
                                   attn_dim=32, attn_layers=4)), ref, "epochs")
        self.assertGreater(
            estimated_seconds(cell("t", "ff+fixed+attn", 1024, 400, 5170001,
                                   attn_dim=32, attn_layers=4)), ref, "hidden")
        self.assertGreater(
            estimated_seconds(cell("t", "ff+fixed+attn", 128, 400, 5170001,
                                   attn_dim=64, attn_layers=4)), ref, "attn_dim")
        self.assertGreater(
            estimated_seconds(cell("t", "ff+fixed+attn", 128, 400, 5170001,
                                   attn_dim=32, attn_layers=8)), ref, "attn_layers")

    def test_attention_costs_more_than_the_arm_it_extends(self):
        rate = estimated_seconds(cell("t", "ff+fixed", 128, 400, 5170001))
        self.assertGreater(estimated_seconds(self.base()), rate)

    def test_more_timesteps_cost_more(self):
        t100 = estimated_seconds(self.base(contract="fixed-t100"))
        t500 = estimated_seconds(self.base(contract="fixed-t500"))
        self.assertGreater(t500, t100, "a 5x finer contract must not look cheaper")


class ValidityGateTest(unittest.TestCase):
    """Each gate must catch its own defect class, and a healthy cell must pass."""

    def healthy(self):
        """A complete cell, not a partial one.

        This fixture used to omit `mechanical_status` and `temporal_condition`,
        which every real cell carries. Omitting them made the gate look
        satisfied on a payload the instrument never emits, and hid that two of
        the three copies of the gate were not checking them at all.

        It then did the same thing again with `accuracy` — the field every
        published number is computed from, and the one field no gate read. An
        incomplete fixture does not merely fail to test a gate; it actively
        conceals that the gate is missing.
        """
        return {"mechanical_status": "COMPLETE",
                "non_finite_events": 0, "classes_predicted": 20,
                "majority_prediction": 0.11, "silent_fraction": 0.02,
                "saturated_fraction": 0.0, "accuracy": 0.72,
                "temporal_condition": "intact",
                "epoch_max_gradient_norm": [0.4, 1.2, 0.9]}

    def problems(self, **override):
        import analyse_wave8
        payload = self.healthy()
        payload.update(override)
        return analyse_wave8.validity_problems(payload)

    def test_a_healthy_cell_reports_no_problem(self):
        self.assertEqual(self.problems(), [])

    def test_each_defect_class_is_caught(self):
        for field, bad in (("non_finite_events", 1),
                           ("classes_predicted", 19),
                           ("majority_prediction", 0.31),
                           ("silent_fraction", 0.96),
                           ("saturated_fraction", 0.06)):
            with self.subTest(field=field):
                self.assertTrue(self.problems(**{field: bad}),
                                f"{field}={bad} slipped through the gate")

    def test_a_collapsed_readout_cannot_pass(self):
        """The AZ8-6 shape: 9 classes predicted, 83% in one of them."""
        self.assertTrue(self.problems(classes_predicted=9, majority_prediction=0.826))


class ReusedControlTest(unittest.TestCase):
    """Waves 8-10 reuse 96 archived controls rather than re-running them. That is
    only legitimate while the binary is the same and the files have not moved."""

    def test_pinned_binary_must_match_across_campaigns(self):
        import analyse_wave8
        v1 = json.loads((ROOT / analyse_wave8.V1_MANIFEST).read_text())["binary_sha256"]
        v2 = json.loads((ROOT / analyse_wave8.V2_MANIFEST).read_text())["pinned_binary_sha256"]
        self.assertEqual(v1, v2, "reused controls came from a different instrument")

    def test_a_drifted_reused_cell_is_refused(self):
        """Negative test: the guard must reject a cell whose hash moved."""
        import analyse_wave8
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "shd_attention_campaign_v1" / "cells"
            d.mkdir(parents=True)
            name = "fake__s5170001.json"
            (d / name).write_text(json.dumps({"accuracy": 0.5}))
            analyse_wave8._V1_HASHES = {name: "0" * 64}   # a hash it cannot match
            with self.assertRaises(SystemExit):
                analyse_wave8.load(str(d), "fake")
            analyse_wave8._V1_HASHES = None

    def test_every_archived_cell_matches_its_recorded_hash(self):
        import hashlib
        man = json.loads((ROOT / "results/shd_attention_campaign_v1/manifest.json").read_text())
        root = ROOT / "results/shd_attention_campaign_v1/cells"
        checked = 0
        for name, recorded in man["cells"].items():
            path = root / name
            if not path.is_file():
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(actual, recorded, f"{name} drifted on disk")
            checked += 1
        self.assertGreater(checked, 500, "the archive shrank - check before trusting this")


class ClaimProtocolTest(unittest.TestCase):
    """`claim_next.py` decides what every worker runs. Its failure modes are
    silent by nature: hand the same cell to two workers, or make a transient
    S3 error look like an empty queue and shut a healthy fleet down early.

    The real conditional PUT is S3's to guarantee. What is tested here is the
    decision logic around it, by substituting the subprocess boundary.
    """

    def setUp(self):
        import claim_next
        self.mod = claim_next
        self.plan = [{"id": f"cell-{i}"} for i in range(5)]

    def run_main(self, listings, put_results):
        """Drive main() with scripted `aws` responses. Returns (stdout, puts)."""
        import io
        import contextlib
        puts = []

        def fake_run(argv, **kwargs):
            class R:
                pass
            r = R()
            r.returncode = 0
            r.stderr = ""
            if argv[1] == "s3api" and argv[2] == "list-objects-v2":
                prefix = argv[argv.index("--prefix") + 1]
                payload = listings.get(prefix)
                if payload is None:
                    r.returncode = 1
                    r.stderr = "transient"
                    r.stdout = ""
                else:
                    r.stdout = json.dumps(
                        {"Contents": [{"Key": prefix + k} for k in payload]})
                return r
            if argv[1] == "s3api" and argv[2] == "put-object":
                key = argv[argv.index("--key") + 1]
                puts.append(key)
                won = put_results.pop(0)
                r.returncode = 0 if won else 1
                # A losing PUT must look like what S3 actually returns. A bare
                # non-zero exit is an *error*, and since 2026-08-22 claim_next
                # refuses to mistake one for the other.
                r.stderr = "" if won else (
                    "An error occurred (PreconditionFailed) when calling the "
                    "PutObject operation")
                r.stdout = ""
                return r
            # The published queue, re-read per claim so a republished ordering
            # reaches a running worker rather than only the next instance to boot.
            if argv[1] == "s3" and argv[2] == "cp" and argv[3].endswith("/input/cells.json"):
                r.stdout = json.dumps(self.plan)
                return r
            raise AssertionError(f"unexpected call {argv}")

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(self.plan, fh)
            plan_path = fh.name
        original, self.mod.subprocess.run = self.mod.subprocess.run, fake_run
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.mod.main.__wrapped__() if hasattr(self.mod.main, "__wrapped__") else \
                    self._invoke(plan_path)
            return buf.getvalue().strip(), puts
        finally:
            self.mod.subprocess.run = original
            Path(plan_path).unlink()

    def _invoke(self, plan_path):
        old = sys.argv
        sys.argv = ["claim_next.py", "bkt", "--plan", plan_path]
        try:
            self.mod.main()
        finally:
            sys.argv = old

    def test_a_transient_list_failure_raises_instead_of_claiming_everything(self):
        """The comment in `keys()` names this exact hazard. Pin it.

        If a failed listing returned an empty set, every cell would look
        unclaimed and every worker would race for cell 0."""
        with self.assertRaises(SystemExit):
            self.run_main(listings={}, put_results=[True])

    def test_already_finished_and_already_claimed_cells_are_skipped(self):
        out, puts = self.run_main(
            listings={"results/": ["cell-0.json", "cell-1.json"],
                      "claims/": ["cell-2"]},
            put_results=[True])
        self.assertEqual(out, "cell-3", "skipped past done and held to the first free cell")
        self.assertEqual(puts, ["claims/cell-3"], "must not PUT a cell it already knows is taken")

    def test_losing_a_race_moves_on_rather_than_giving_up(self):
        """A failed conditional PUT means another worker won, not that the
        queue is empty."""
        out, puts = self.run_main(
            listings={"results/": [], "claims/": []},
            put_results=[False, False, True])
        self.assertEqual(out, "cell-2")
        self.assertEqual(puts, ["claims/cell-0", "claims/cell-1", "claims/cell-2"])

    def test_a_drained_queue_prints_nothing(self):
        out, puts = self.run_main(
            listings={"results/": [f"cell-{i}.json" for i in range(5)], "claims/": []},
            put_results=[])
        self.assertEqual(out, "", "an empty queue must print nothing, not a stale id")
        self.assertEqual(puts, [], "nothing left to claim means no PUT at all")

    def test_a_claimed_cell_is_never_handed_out_twice_in_one_pass(self):
        out, _ = self.run_main(
            listings={"results/": [], "claims/": ["cell-0", "cell-1", "cell-2", "cell-3"]},
            put_results=[True])
        self.assertEqual(out, "cell-4")


class CollectAndTeardownTest(unittest.TestCase):
    """`collect.py` decides what "done" means and `teardown.py` decides what gets
    destroyed. Both are one substituted subprocess boundary away from testable,
    and both have failure modes that are silent rather than loud: a paginated
    listing that stops early undercounts a finished campaign, and a teardown
    whose filter is wrong either spares a burning fleet or terminates something
    that is not ours.
    """

    def scripted(self, module, responses):
        """Replace the subprocess boundary with a scripted transcript."""
        calls = []

        def fake_run(argv, **kwargs):
            class R:
                pass
            r = R()
            calls.append(argv)
            key = next((k for k in responses if k in " ".join(argv)), None)
            if key is None:
                r.returncode, r.stdout, r.stderr = 0, "", ""
            else:
                payload = responses[key]
                if payload is FAIL:
                    r.returncode, r.stdout, r.stderr = 1, "", "boom"
                else:
                    r.returncode, r.stdout, r.stderr = 0, json.dumps(payload), ""
            return r

        original, module.subprocess.run = module.subprocess.run, fake_run
        return original, calls

    def test_a_gate_report_that_names_no_binary_is_reported_not_dropped(self):
        """The multi-binary warning is the check that protects reused controls,
        and it used to be the one thing a malformed gate report could silence.

        `collect.py` read `payload["binary_sha256"]` unguarded, so a report from
        an older bootstrap raised KeyError *after* the Gate F verdicts had
        printed - taking the binary check with it, and leaving a run that looked
        clean and simply had nothing to warn about. Two binaries in one campaign
        would then go unreported.

        Skipping such a report is not good enough either: the caller would print
        "single binary across the campaign", which is the strongest claim this
        script makes and the one that needs the most evidence.
        """
        import collect
        reports = {
            "i-old.json": {"instance": "i-old"},               # pre-dates the field
            "i-blank.json": {"binary_sha256": ""},             # present but empty
            "i-bad.json": "not a dict",                        # unparsed payload
            "i-new.json": {"binary_sha256": "a" * 64},
            "i-other.json": {"binary_sha256": "b" * 64},
        }
        binaries, unattributed = collect.attribute_binaries(reports)
        self.assertEqual(binaries, {"a" * 64, "b" * 64},
                         "two distinct binaries must both be seen")
        self.assertEqual(sorted(unattributed),
                         ["i-bad.json", "i-blank.json", "i-old.json"],
                         "every report without a usable binary must be named")

    def test_the_binary_check_still_fires_when_a_report_is_malformed(self):
        """The regression that mattered: one bad report used to hide a real
        two-binary campaign. Here the bad report and the disagreement coexist,
        and the disagreement must still be visible."""
        import collect
        binaries, unattributed = collect.attribute_binaries({
            "i-old.json": {"instance": "i-old"},
            "i-a.json": {"binary_sha256": "a" * 64},
            "i-b.json": {"binary_sha256": "b" * 64},
        })
        self.assertGreater(len(binaries), 1,
                           "a malformed report suppressed the multi-binary warning")
        self.assertEqual(unattributed, ["i-old.json"])

    def test_collect_follows_pagination_instead_of_stopping_at_page_one(self):
        """A campaign larger than one S3 page must not report itself finished."""
        import collect
        pages = iter([
            {"Contents": [{"Key": "results/a.json"}], "NextToken": "more"},
            {"Contents": [{"Key": "results/b.json"}]},
        ])

        def fake_run(argv, **kwargs):
            class R:
                pass
            r = R()
            r.returncode, r.stderr = 0, ""
            r.stdout = json.dumps(next(pages))
            return r

        original, collect.subprocess.run = collect.subprocess.run, fake_run
        try:
            found = collect.keys("bkt", "results/")
        finally:
            collect.subprocess.run = original
        self.assertEqual(found, {"a.json", "b.json"},
                         "the second page was dropped - a finished campaign would read as partial")

    def test_collect_raises_on_an_aws_failure_rather_than_reporting_zero(self):
        """An empty result set and a failed call must never look the same."""
        import collect
        original, _ = self.scripted(collect, {"list-objects-v2": FAIL})
        try:
            with self.assertRaises(SystemExit):
                collect.keys("bkt", "results/")
        finally:
            collect.subprocess.run = original

    def test_claim_next_reads_the_published_queue_not_the_boot_copy(self):
        """A republished queue must reach a running worker.

        `bootstrap.sh` fetches `cells.json` once at instance start. This read
        that local copy, so reordering the queue mid-campaign and republishing
        it was a no-op for every worker already running -- and it looked like it
        had worked. On 2026-08-26 waves 15-17 were reordered shortest-first
        twelve hours in; the fleet went on claiming longest-first from the boot
        copy, and w17 sat at 0/80 while w15 ran to 48/72.
        """
        import claim_next
        boot_order = [{"id": "expensive"}, {"id": "cheap"}]
        published = [{"id": "cheap"}, {"id": "expensive"}]

        def fake_run(argv, **kwargs):
            class R:
                returncode, stderr, stdout = 0, "", ""
            r = R()
            if "cp" in argv:                      # the queue fetch
                r.stdout = json.dumps(published)
            return r

        with tempfile.TemporaryDirectory() as tmp:
            boot = Path(tmp) / "cells.json"
            boot.write_text(json.dumps(boot_order))
            originals = (claim_next.subprocess.run, claim_next.keys, sys.argv)
            claim_next.subprocess.run = fake_run
            claim_next.keys = lambda bucket, prefix: set()
            sys.argv = ["claim_next.py", "bkt", "--plan", str(boot)]
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    claim_next.main()
            finally:
                claim_next.subprocess.run, claim_next.keys, sys.argv = originals

        self.assertEqual(buf.getvalue().strip(), "cheap",
                         "the worker claimed from the boot-time copy; a "
                         "republished queue never reaches a running fleet")

    def test_claim_next_falls_back_to_the_boot_copy_when_s3_is_unreachable(self):
        """Degrade to the boot order rather than stalling the worker."""
        import claim_next
        boot_order = [{"id": "from-boot-copy"}]

        def failing_run(argv, **kwargs):
            class R:
                returncode, stderr, stdout = 1, "network is unreachable", ""
            return R()

        with tempfile.TemporaryDirectory() as tmp:
            boot = Path(tmp) / "cells.json"
            boot.write_text(json.dumps(boot_order))
            originals = (claim_next.subprocess.run, claim_next.keys, sys.argv)
            claim_next.subprocess.run = failing_run
            claim_next.keys = lambda bucket, prefix: set()
            sys.argv = ["claim_next.py", "bkt", "--plan", str(boot)]
            buf, err = io.StringIO(), io.StringIO()
            try:
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                    # The claim attempt also goes through `subprocess.run`, which
                    # fails in this stub, so `claim()` exits by design. What is
                    # under test is what happened BEFORE that: the queue fetch
                    # failed, and the worker fell back to the boot copy and said
                    # so instead of dying on an unreadable queue.
                    with contextlib.suppress(SystemExit):
                        claim_next.main()
            finally:
                claim_next.subprocess.run, claim_next.keys, sys.argv = originals

        self.assertIn("falling back", err.getvalue())

    def test_progress_counts_only_cells_that_are_in_this_plan(self):
        """A bucket holding seventeen waves must not report the new one as done.

        Observed on 2026-08-25, two minutes after waves 15-17 launched: the
        per-wave rows read 0, 0, 0 and the TOTAL line read `187/224 (83%)`,
        because `done` is every result in the bucket and the bucket still held
        every earlier wave. A progress line that can read 83% at 0% is worse
        than none, since the number it prints is the one someone acts on.
        """
        import collect
        plan = [{"id": "w99new__a", "wave": "w99new"},
                {"id": "w99new__b", "wave": "w99new"}]
        # One result from this plan, three carried over from earlier waves.
        results = {"w99new__a.json", "w10con__x.json", "w10con__y.json",
                   "w13rec__z.json"}

        originals = (collect.keys, collect.aws, sys.argv)
        collect.keys = lambda bucket, prefix: (
            results if prefix == "results/" else set())
        # The plan fetch returns the plan; the claims listing returns a page.
        def fake_aws(*argv, **kw):
            return {"Contents": []} if "list-objects-v2" in argv else plan

        collect.aws = fake_aws
        sys.argv = ["collect.py", "--bucket", "bkt"]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                collect.main()
        finally:
            collect.keys, collect.aws, sys.argv = originals

        out = buf.getvalue()
        total_line = next(l for l in out.splitlines() if l.startswith("TOTAL"))
        self.assertIn("(50%)", total_line,
                      f"one of two planned cells is done, so 50%: {total_line!r}")
        self.assertIn("from earlier plans", out,
                      "the carried-over results must be reported, not hidden")

    def test_teardown_only_ever_targets_tagged_campaign_instances(self):
        """The blast radius is the whole point. The describe call must filter by
        the campaign tag, and terminate must receive exactly what it returned.

        AMENDED 2026-08-22 with the client-side tag re-check: the two instances
        now carry the `Project` tag they always had in reality, because since
        that date teardown terminates only instances whose own tags confirm the
        campaign. Untagged ids are refused, which is what
        `TeardownBlastRadiusTest` below pins; the claim here is unchanged — a
        confirmed instance reaches terminate, unaltered and unabridged."""
        import teardown
        tags = [{"Key": "Project", "Value": "binn-campaign"}]
        described = {"Reservations": [{"Instances": [
            {"InstanceId": "i-aaa", "Tags": tags},
            {"InstanceId": "i-bbb", "Tags": tags}]}]}
        original, calls = self.scripted(teardown, {"describe-instances": described})
        try:
            old_argv, sys.argv = sys.argv, ["teardown.py", "--bucket", "bkt"]
            try:
                teardown.main()
            finally:
                sys.argv = old_argv
        finally:
            teardown.subprocess.run = original

        describe = next(c for c in calls if "describe-instances" in c)
        self.assertTrue(
            any(f"Values={teardown.TAG}" in part for part in describe),
            "describe-instances is not filtered by the campaign tag")
        terminate = next((c for c in calls if "terminate-instances" in c), None)
        self.assertIsNotNone(terminate, "instances were found but never terminated")
        self.assertEqual([p for p in terminate if p.startswith("i-")], ["i-aaa", "i-bbb"],
                         "terminate must receive exactly the described instances")

    def test_teardown_never_deletes_the_results_bucket(self):
        """The bucket holds the evidence. `--bucket` is documented as
        'printed for reference; never deleted' - hold it to that."""
        import teardown
        original, calls = self.scripted(teardown, {"describe-instances": {"Reservations": []}})
        try:
            old_argv, sys.argv = sys.argv, ["teardown.py", "--bucket", "bkt"]
            try:
                teardown.main()
            finally:
                sys.argv = old_argv
        finally:
            teardown.subprocess.run = original
        flat = [" ".join(c) for c in calls]
        self.assertFalse([c for c in flat if "rb" in c.split() or "delete-bucket" in c],
                         f"teardown attempted to remove a bucket: {flat}")


# ---------------------------------------------------------------------------
# A shared `aws` CLI double for the three scripts below.
#
# All three reach AWS through `subprocess.run(["aws", ...])` and nothing else,
# so that single call is the entire seam; faking it needs no network, no
# credentials and no new dependency. The double records every argv it is handed
# and every test below asserts on that transcript, which is the thing that stops
# a test from going green because the script stopped calling AWS at all.
# ---------------------------------------------------------------------------


class FakeAws:
    """Record every `aws` invocation and reply from a scripted handler.

    `handler(argv)` returns `(returncode, stdout, stderr)`. A call the handler
    does not recognise raises rather than returning a benign empty reply: an
    unanticipated AWS call is a change in behaviour, not a detail to swallow.
    """

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def __call__(self, argv, **kwargs):
        argv = list(argv)
        self.calls.append(argv)
        code, stdout, stderr = self.handler(argv)
        return types.SimpleNamespace(returncode=code, stdout=stdout, stderr=stderr)

    def matching(self, *words):
        """Every recorded call whose argv contains all of `words`."""
        return [c for c in self.calls if all(w in c for w in words)]


class AwsScriptedTest(unittest.TestCase):
    """Base class: patch one module's subprocess boundary, keep the transcript.

    The fake is stored on `self` rather than returned, so a test whose script is
    expected to raise can still inspect what it managed to call first.
    """

    def drive(self, module, handler, argv, entry):
        self.fake = FakeAws(handler)
        self.stdout = ""
        buf = io.StringIO()
        old_argv, sys.argv = sys.argv, argv
        original, module.subprocess.run = module.subprocess.run, self.fake
        try:
            with contextlib.redirect_stdout(buf):
                return entry()
        finally:
            module.subprocess.run = original
            sys.argv = old_argv
            self.stdout = buf.getvalue()


class ClaimConditionalPutTest(AwsScriptedTest):
    """The conditional PUT itself — the one line the whole protocol rests on.

    `ClaimProtocolTest` above covers which cell gets chosen. It never looks at
    *how* the claim is written, so dropping `--if-none-match` — which turns the
    atomic claim into a plain overwrite and lets every worker claim the same
    cell — leaves all of those tests green. That is what this class pins, along
    with the two ways the PUT can come back other than "won".
    """

    def setUp(self):
        import claim_next
        self.mod = claim_next
        self.plan = [{"id": f"cell-{i}"} for i in range(4)]

    def script(self, done=(), held=(), put_codes=(), put_stderr=""):
        """Two listings and a scripted run of PUT exit codes (0 = claim won).

        Once `put_codes` runs out every further PUT fails, which is the shape of
        a credentials or policy problem rather than a lost race.
        """
        listings = {"results/": list(done), "claims/": list(held)}
        codes = list(put_codes)
        plan = self.plan

        def handler(argv):
            if argv[1:3] == ["s3api", "list-objects-v2"]:
                prefix = argv[argv.index("--prefix") + 1]
                body = {"Contents": [{"Key": prefix + k} for k in listings[prefix]]}
                return 0, json.dumps(body), ""
            # The published queue, re-read on every claim so that a republished
            # ordering reaches a running worker. Serving it here rather than
            # letting it fall through to the boot copy keeps these tests
            # exercising the path the fleet actually takes.
            if argv[1:3] == ["s3", "cp"] and argv[3].endswith("/input/cells.json"):
                return 0, json.dumps(plan), ""
            if argv[1:3] == ["s3api", "put-object"]:
                return (codes.pop(0) if codes else 1), "", put_stderr
            raise AssertionError(f"unexpected aws call: {argv}")

        return handler

    def claim(self, handler, plan=None):
        if plan is not None:
            self.plan = plan          # the handler serves this as the published queue
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cells.json"
            path.write_text(json.dumps(self.plan))
            return self.drive(self.mod, handler,
                              ["claim_next.py", "bkt", "--plan", str(path)],
                              self.mod.main)

    def test_the_claim_is_written_as_a_conditional_put(self):
        """Without `--if-none-match *` the PUT overwrites an existing claim, so
        two workers both 'win' the same cell and one cell's compute is spent
        twice while another is never run. Nothing downstream would notice."""
        self.claim(self.script(put_codes=[0]))
        puts = self.fake.matching("s3api", "put-object")
        self.assertEqual(len(puts), 1, "the claim was never written to S3")
        argv = puts[0]
        self.assertIn("--if-none-match", argv, "the claim PUT is not conditional")
        self.assertEqual(argv[argv.index("--if-none-match") + 1], "*",
                         "a conditional PUT must be conditional on *any* existing object")
        self.assertEqual(argv[argv.index("--key") + 1], "claims/cell-0")

    def test_a_precondition_failure_is_a_lost_race_not_a_crash(self):
        """What S3 actually returns when another worker got there first. The
        loser must walk on to the next cell, not abort and not re-PUT."""
        rc = self.claim(self.script(
            put_codes=[1, 0],
            put_stderr="An error occurred (PreconditionFailed) when calling the "
                       "PutObject operation: At least one of the pre-conditions "
                       "you specified did not hold"))
        self.assertEqual(rc, 0)
        self.assertEqual(self.stdout.strip(), "cell-1")
        self.assertEqual([c[c.index("--key") + 1] for c in
                          self.fake.matching("s3api", "put-object")],
                         ["claims/cell-0", "claims/cell-1"])

    def test_a_held_claim_is_never_written_over(self):
        """A cell that is already claimed must not even be PUT at. The claim
        object carries no body, so a second PUT would be invisible after the
        fact — the only evidence is that it was never attempted."""
        rc = self.claim(self.script(held=["cell-0", "cell-1"], put_codes=[0]))
        self.assertEqual(rc, 0)
        self.assertEqual(self.stdout.strip(), "cell-2")
        self.assertEqual([c[c.index("--key") + 1] for c in
                          self.fake.matching("s3api", "put-object")],
                         ["claims/cell-2"])

    def test_done_is_read_from_result_objects_and_nothing_else(self):
        """`done` is the set of `results/<id>.json`. A partial upload landing as
        `cell-0.json.part`, or a bare `cell-0` marker, must not retire the cell:
        the campaign would come up one result short with no error anywhere."""
        rc = self.claim(self.script(
            done=["cell-0.json.part", "cell-1", "cell-2.json"], put_codes=[0]))
        self.assertEqual(rc, 0)
        self.assertEqual(self.stdout.strip(), "cell-0",
                         "a partial upload was mistaken for a finished cell")

    def test_a_drained_queue_exits_zero_having_actually_asked_s3(self):
        """Both facts matter. Exit 0 with no output is how the worker learns the
        campaign is over; and the listings must really have happened, or this
        test would pass just as well against a script that does nothing."""
        rc = self.claim(self.script(done=[f"cell-{i}.json" for i in range(4)]))
        self.assertEqual(rc, 0)
        self.assertEqual(self.stdout.strip(), "")
        self.assertEqual(len(self.fake.matching("s3api", "list-objects-v2")), 2,
                         "claim_next must list both results/ and claims/")
        self.assertEqual(self.fake.matching("s3api", "put-object"), [])

    def test_an_authorisation_failure_is_never_mistaken_for_a_drained_queue(self):
        """Repaired 2026-08-22. This was how a whole fleet retired itself.

        A PUT can fail for a reason that is not a lost race — expired instance
        credentials, a revoked bucket policy, the wrong region — and when it
        does, it fails for *every* cell in the plan. The old code treated all of
        them as lost races, walked the entire plan, printed nothing and returned
        0. `bootstrap.sh:148` reads empty stdout as `no work left`; the worker
        returns, `wait` completes, and line 169 runs `shutdown -h now`. The
        campaign came back short with the only trace in a console log.

        Now it raises on the first such failure, which the worker loop already
        handles by sleeping and retrying. **It must also give up immediately** —
        walking the rest of the plan would issue one doomed PUT per cell and bury
        the real error under the last one."""
        with self.assertRaises(SystemExit) as caught:
            self.claim(self.script(put_stderr="An error occurred (AccessDenied)"))
        self.assertNotEqual(caught.exception.code, 0,
                            "a credentials failure must not exit like a clean drain")
        self.assertIn("AccessDenied", str(caught.exception.code),
                      "the operator needs the real reason, not a generic message")
        self.assertEqual(len(self.fake.matching("s3api", "put-object")), 1,
                         "it must stop at the first real error, not try all four")


class CollectDownloadTest(AwsScriptedTest):
    """`collect.py --out` is how cells leave S3 and become the local record.

    Everything about *which* bytes get written is delegated to `aws s3 sync`,
    so what can be tested here is the contract collect hands it and what collect
    claims afterwards. Both turn out to be weaker than the printed summary
    suggests, and the tests below pin that rather than assert it away.
    """

    #: The smallest payload `collect.cell_problem` accepts, with plausible values.
    #: Spelled out here rather than imported from the collector so that a test
    #: cell stops being valid the moment the collector's idea of a cell changes —
    #: importing the requirement would make every test below agree with whatever
    #: the code currently demands, including nothing.
    VALID_CELL = {"accuracy": 0.8198, "non_finite_events": 0, "classes_predicted": 20,
                  "majority_prediction": 0.0985, "silent_fraction": 0.0156,
                  "saturated_fraction": 0.0}

    def setUp(self):
        import collect
        self.mod = collect
        self.plan = [{"id": "cell-0", "wave": "w1"}, {"id": "cell-1", "wave": "w1"}]

    def write_cell(self, target, name, **override):
        """Write one cell that the collector's validation pass accepts."""
        target.mkdir(parents=True, exist_ok=True)
        (target / name).write_text(json.dumps(dict(self.VALID_CELL, **override)))

    def script(self, results=(), claims=(), failures=(), sync=0, on_sync=None):
        listings = {"results/": list(results), "claims/": list(claims),
                    "failures/": list(failures), "gates/": []}
        stamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        def handler(argv):
            joined = " ".join(argv)
            if argv[1:3] == ["s3", "cp"] and "input/cells.json" in joined:
                return 0, json.dumps(self.plan), ""
            if argv[1:3] == ["s3api", "list-objects-v2"]:
                prefix = argv[argv.index("--prefix") + 1]
                # Fresh timestamps: every claim is younger than the orphan cutoff.
                body = {"Contents": [{"Key": prefix + k, "LastModified": stamp}
                                     for k in listings[prefix]]}
                return 0, json.dumps(body), ""
            if argv[1:3] == ["s3", "sync"]:
                if on_sync is not None:
                    on_sync(Path(argv[4]))
                return sync, "", ("boom" if sync else "")
            raise AssertionError(f"unexpected aws call: {argv}")

        return handler

    def collect(self, handler, extra=()):
        return self.drive(self.mod, handler,
                          ["collect.py", "--bucket", "bkt", *extra], self.mod.main)

    def test_the_sync_asks_for_the_results_prefix_and_nothing_wider(self):
        """The whole download is one delegated call, so its argv is the contract.
        `--delete` in particular must never appear: the out directory is where
        the archived record lives, and sync would prune it to match S3."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cells"
            self.collect(self.script(results=["cell-0.json"]), ["--out", str(out)])
            syncs = self.fake.matching("s3", "sync")
            self.assertEqual(len(syncs), 1, "nothing was downloaded at all")
            self.assertEqual(syncs[0], ["aws", "s3", "sync", "s3://bkt/results/",
                                        str(out), "--quiet"])
            self.assertNotIn("--delete", syncs[0],
                             "sync would delete local cells that are no longer in S3")

    def test_an_existing_local_cell_is_left_to_the_cli_to_judge(self):
        """HAZARD, pinned as it stands.

        `aws s3 sync` compares size and mtime, never content. A local cell that
        was edited in place without changing its length is therefore never
        re-downloaded, and collect still adds no *content* check of its own — no
        hash, no comparison against S3. The manifest in
        `results/shd_attention_campaign_v1` is what catches that class of drift;
        the collector does not.

        AMENDED 2026-08-22: collect now re-reads every collected cell, so the
        drifted file here is a complete, valid cell rather than the fragment it
        used to be — otherwise this test would pass on the validation pass
        catching a truncation, which is a different claim from the one it makes.
        Drift that keeps the schema and the length intact is still invisible,
        and the assertion is deliberately about what collect does *not* do."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cells"
            self.write_cell(out, "cell-0.json", accuracy=0.99)
            drifted = out / "cell-0.json"
            before = drifted.read_text()
            rc = self.collect(self.script(results=["cell-0.json"]), ["--out", str(out)])
            self.assertEqual(rc, 0, "a well-formed cell that drifted still reads as clean")
            self.assertEqual(drifted.read_text(), before)
            argv = self.fake.matching("s3", "sync")[0]
            for flag in ("--exact-timestamps", "--size-only"):
                self.assertNotIn(flag, argv)

    def test_a_sync_that_downloads_nothing_reports_nothing_downloaded(self):
        """INVERTED 2026-08-22. It used to assert `synced 3 cells` here.

        `synced N cells` was `len(target.glob('*.json'))` — everything already in
        the directory, fetched by this run or not — so this exact scenario, a
        sync that downloads nothing onto three stale files, printed a line that
        read as three fresh cells. The count is now taken by comparing the
        directory across the sync, so the same scenario must report zero.

        The stale files are complete cells, because the count and the validation
        pass are separate claims and this test is only about the count."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cells"
            for i in range(3):
                self.write_cell(out, f"stale-{i}.json")
            rc = self.collect(self.script(results=[]), ["--out", str(out)])
            self.assertEqual(rc, 0, "three good cells and no download is not a failure")
            self.assertIn("downloaded 0 cells", self.stdout,
                          "the count still reflects the directory, not the download")
            self.assertNotIn("downloaded 3", self.stdout)
            # The directory total is still worth printing - it is how an operator
            # sees the collection growing - but it is labelled as what it is.
            self.assertIn("cells on disk: 3", self.stdout)

    def test_only_the_cells_the_sync_wrote_are_counted_as_downloaded(self):
        """The other half of the same claim: zero must not be the only number
        this can print, or a collector that reported `downloaded 0` forever
        would pass the test above.

        Two cells sit in the directory; the sync writes one of them and leaves
        the other untouched. A directory count says 3, a download count says 2
        (one rewritten, one new), and the two must not be confusable."""
        def sync(target):
            self.write_cell(target, "cell-0.json", accuracy=0.77)   # rewritten
            self.write_cell(target, "cell-2.json")                  # new

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cells"
            self.write_cell(out, "cell-0.json")
            self.write_cell(out, "cell-1.json")
            rc = self.collect(self.script(results=["cell-0.json", "cell-2.json"],
                                          on_sync=sync), ["--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertIn("downloaded 2 cells", self.stdout,
                          "a cell the sync rewrote and a cell it created are both "
                          "downloads; a cell it never touched is not")
            self.assertIn("cells on disk: 3", self.stdout)

    def test_a_failed_download_aborts_loudly_and_reports_no_count(self):
        """A partial sync must not be summarised as a collection. The truncated
        file it leaves behind is still on disk afterwards — sync's size compare
        is what re-fetches it next run — so the guarantee tested here is the
        narrow one: collect exits non-zero and reports no collection at all,
        rather than handing a short cell set to an analyser."""""
        def truncate(target):
            target.mkdir(parents=True, exist_ok=True)
            (target / "cell-0.json").write_text('{"accur')

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cells"
            with self.assertRaises(SystemExit):
                self.collect(self.script(results=["cell-0.json"], sync=1,
                                         on_sync=truncate), ["--out", str(out)])
            # Checked against the current wording, not the retired one: asserting
            # the absence of a string the script can no longer print anywhere is
            # a check that cannot fail.
            self.assertNotIn("downloaded", self.stdout)
            self.assertNotIn("validated", self.stdout)
            self.assertTrue((out / "cell-0.json").exists(),
                            "the truncated file is left behind - the next sync's "
                            "size compare is what repairs it, not collect")

    def test_a_truncated_cell_is_reported_and_never_folded_into_the_total(self):
        """INVERTED 2026-08-22. It used to assert `synced 1 cells` for this.

        Nothing in collect parsed what it downloaded, so a half-written cell
        counted toward the total exactly like a good one and the only trace was
        a JSONDecodeError days later, inside an analyser, on a machine that no
        longer had the fleet. Collect now reads every cell in the target
        directory: the truncated one is named, counted apart from the usable
        ones, and the run does not exit clean."""
        def truncate(target):
            target.mkdir(parents=True, exist_ok=True)
            (target / "cell-0.json").write_text('{"accur')

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cells"
            rc = self.collect(self.script(results=["cell-0.json"], on_sync=truncate),
                              ["--out", str(out)])
            self.assertEqual(rc, 1, "a corrupt cell must not exit like a clean collection")
            self.assertIn("1 INVALID", self.stdout)
            self.assertIn("INVALID cell-0.json", self.stdout,
                          "the operator needs the filename, not just a count")
            self.assertIn("0 usable", self.stdout,
                          "a cell that does not parse was still counted as usable")
            # Unchanged, and deliberately so: collect does not repair or delete
            # what it found. The next sync's size compare is what re-fetches it.
            self.assertTrue((out / "cell-0.json").exists())

    def test_a_cell_that_parses_but_lacks_the_gate_fields_is_refused(self):
        """The subtler half of the same hazard. A cell can be valid JSON and
        still be unusable: `validity_problems` in both analysers reads
        `cell["classes_predicted"]` and the other prereg §5 gates with `[]`, not
        `.get`, so a cell missing one is a KeyError at analysis time — after the
        fleet is gone. Truncation is not the only way a cell arrives short."""
        def partial(target):
            target.mkdir(parents=True, exist_ok=True)
            payload = dict(self.VALID_CELL)
            del payload["classes_predicted"]
            (target / "cell-0.json").write_text(json.dumps(payload))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cells"
            rc = self.collect(self.script(results=["cell-0.json"], on_sync=partial),
                              ["--out", str(out)])
            self.assertEqual(rc, 1)
            self.assertIn("classes_predicted", self.stdout,
                          "the report must name the missing field")

    def test_a_directory_of_good_cells_validates_clean(self):
        """The positive case, without which every assertion above is satisfied
        by a collector that calls everything invalid."""
        def sync(target):
            self.write_cell(target, "cell-0.json")
            self.write_cell(target, "cell-1.json")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cells"
            rc = self.collect(self.script(results=["cell-0.json", "cell-1.json"],
                                          on_sync=sync), ["--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertIn("validated 2 cells: 2 usable, 0 INVALID", self.stdout)
            self.assertNotIn("INVALID cell", self.stdout)

    def test_a_plan_file_beside_the_cells_is_not_reported_as_a_broken_cell(self):
        """The validation pass must not cry wolf.

        A collection directory holds more than cells — `results/shd_attention_
        campaign_v2` keeps `plan_w8.json` and `manifest.json` right beside its 96
        cells, and both would fail a cell schema check on their first line. An
        operator who sees `INVALID plan_w8.json` once stops reading the line, at
        which point a real truncated cell scrolls past unread. So the pass is
        scoped to files that S3 says are results, and everything else is
        reported as unchecked rather than as broken."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cells"
            self.write_cell(out, "cell-0.json")
            (out / "plan_w8.json").write_text(json.dumps([{"id": "cell-0"}]))
            rc = self.collect(self.script(results=["cell-0.json"]), ["--out", str(out)])
            self.assertEqual(rc, 0, "a plan file was treated as a corrupt cell")
            self.assertIn("validated 1 cells: 1 usable, 0 INVALID", self.stdout)
            self.assertNotIn("INVALID plan_w8.json", self.stdout)
            self.assertIn("were not checked", self.stdout,
                          "a file that was skipped must be declared, not just skipped")

    def test_a_young_claim_is_never_released_back_to_the_queue(self):
        """`--release-orphans` deletes claim objects, which is the one
        destructive thing collect can do. A claim younger than the cutoff is a
        cell that is running right now; releasing it duplicates the work."""
        self.collect(self.script(results=[], claims=["cell-0", "cell-1"]),
                     ["--release-orphans"])
        self.assertEqual(self.fake.matching("s3", "rm"), [],
                         "a claim in flight was handed back to the queue")
        self.assertIn("releasable: 0", self.stdout)


class TeardownBlastRadiusTest(AwsScriptedTest):
    """`teardown.py` is the only script here that destroys anything.

    `CollectAndTeardownTest` above covers the happy path: tagged instances in,
    the same ids out. These are the edges — nothing found, a reply that is not
    a reply, and the question of what teardown actually trusts.
    """

    def setUp(self):
        import teardown
        self.mod = teardown

    def script(self, described):
        def handler(argv):
            if "describe-instances" in argv:
                return 0, (described if isinstance(described, str)
                           else json.dumps(described)), ""
            if "terminate-instances" in argv:
                return 0, json.dumps({"TerminatingInstances": []}), ""
            if argv[1] == "iam":
                return 0, "", ""
            raise AssertionError(f"unexpected aws call: {argv}")

        return handler

    def tear(self, described, extra=()):
        return self.drive(self.mod, self.script(described),
                          ["teardown.py", "--region", "us-east-1", *extra],
                          self.mod.main)

    def test_an_empty_fleet_terminates_nothing(self):
        """The filter coming back empty means the fleet is already gone, and the
        only safe reading of that is to terminate nothing at all."""
        rc = self.tear({"Reservations": []})
        self.assertEqual(rc, 0)
        self.assertEqual(self.fake.matching("ec2", "terminate-instances"), [])
        self.assertIn("no campaign instances running", self.stdout)
        self.assertEqual(len(self.fake.matching("ec2", "describe-instances")), 1,
                         "it must still have asked EC2 - not asking is not the same "
                         "as being told there is nothing there")

    def test_a_malformed_describe_reply_terminates_nothing(self):
        """`aws()` only parses stdout that starts with `{` or `[`; anything else
        comes back as a string. A string has no `.get`, so a garbled or empty
        reply raises before the terminate call is built. Ugly, but closed."""
        with self.assertRaises(AttributeError):
            self.tear("Unable to locate credentials")
        self.assertEqual(self.fake.matching("ec2", "terminate-instances"), [],
                         "a reply that could not be parsed still reached terminate")

    def test_an_instance_whose_tags_say_it_is_someone_elses_is_refused(self):
        """INVERTED 2026-08-22. It used to assert that `i-not-ours` was
        terminated, and to say so in its own failure message.

        The tag filter was sent to EC2 and whatever came back was terminated:
        the reply's tags were never read, so a widened filter, another region's
        instances or a hand-edited call reached `terminate-instances` without a
        second look. The instance in this reply is explicitly tagged to another
        project and arrives through the filter anyway — which is exactly the
        shape of the failure the filter is supposed to make impossible. It must
        now survive, be named, and take the exit status with it."""
        rc = self.tear({"Reservations": [{"Instances": [
            {"InstanceId": "i-not-ours", "Tags": [{"Key": "Project",
                                                   "Value": "someone-else"}]}]}]})
        self.assertEqual(self.fake.matching("ec2", "terminate-instances"), [],
                         "an instance tagged to another project was terminated")
        self.assertNotEqual(rc, 0, "a refusal must not exit like a clean teardown")
        self.assertIn("REFUSED", self.stdout)
        self.assertIn("i-not-ours", self.stdout,
                      "the operator needs the id that was refused")

    def test_an_untagged_instance_is_refused(self):
        """The commoner shape of the same thing: a reply with no `Tags` at all.

        That is what a `--query` that projects only `InstanceId`, or an instance
        that genuinely carries no tags, looks like from here. There is nothing
        in it that says the instance is ours, and 'nothing that says no' is not
        confirmation — this is the script that destroys things."""
        rc = self.tear({"Reservations": [{"Instances": [{"InstanceId": "i-bare"}]}]})
        self.assertEqual(self.fake.matching("ec2", "terminate-instances"), [],
                         "an instance with no tags at all was terminated")
        self.assertNotEqual(rc, 0)
        self.assertIn("i-bare", self.stdout)

    def test_a_confirmed_instance_is_still_terminated_beside_a_refused_one(self):
        """Both halves in one reply, because a check that refuses everything
        would satisfy the two tests above and leave a burning fleet up.

        The confirmed instance is terminated and the unconfirmed one is not, in
        the same run, and terminate receives only the confirmed id."""
        rc = self.tear({"Reservations": [{"Instances": [
            {"InstanceId": "i-ours",
             "Tags": [{"Key": "Name", "Value": "w3"},
                      {"Key": "Project", "Value": "binn-campaign"}]},
            {"InstanceId": "i-theirs", "Tags": [{"Key": "Project", "Value": "other"}]}]}]})
        terminate = self.fake.matching("ec2", "terminate-instances")
        self.assertEqual(len(terminate), 1, "the confirmed instance was left running")
        self.assertEqual([p for p in terminate[0] if p.startswith("i-")], ["i-ours"],
                         "terminate must receive the confirmed instance and nothing else")
        self.assertNotEqual(rc, 0, "a partial teardown is not a clean one")
        self.assertIn("i-theirs", self.stdout)

    def test_iam_is_left_alone_unless_removal_is_asked_for(self):
        """Deleting the instance profile out from under a fleet that is still
        running breaks every worker's S3 access mid-cell. It must take the flag."""
        self.tear({"Reservations": []})
        self.assertEqual([c for c in self.fake.calls if c[1] == "iam"], [])
        self.tear({"Reservations": []}, ["--remove-iam"])
        self.assertTrue([c for c in self.fake.calls if c[1] == "iam"],
                        "--remove-iam did nothing")



class SharedValidityOwnerTest(unittest.TestCase):
    """The checks the three drifted copies did not have, and the one owner.

    Every test here fails against the pre-2026-08-22 tooling: `analyse_wave8`
    carried its own gate with no temporal audit, no `mechanical_status`, no
    plan/cell agreement and no magnitude check, and wave 9 and wave 10 both
    scored their cells through it.
    """

    def cell(self, **override):
        payload = {"mechanical_status": "COMPLETE", "non_finite_events": 0,
                   "classes_predicted": 20, "majority_prediction": 0.11,
                   "silent_fraction": 0.02, "saturated_fraction": 0.0,
                   # Every real cell carries this; a fixture without it was not
                   # a realistic cell, and the gate now reads it.
                   "accuracy": 0.72,
                   "temporal_condition": "intact",
                   "epoch_max_gradient_norm": [0.4, 1.2, 0.9]}
        payload.update(override)
        return payload

    def test_all_three_analysers_share_one_owner(self):
        """Re-drift is the failure this is guarding against, not a first drift."""
        import analyse_campaign
        import analyse_wave8
        sys.path.insert(0, str(ROOT / "scripts" / "azure"))
        import analyse as azure_analyse

        import cell_validity
        for module in (analyse_wave8, analyse_campaign, azure_analyse):
            self.assertIs(
                module.validity_problems,
                cell_validity.validity_problems,
                f"{module.__name__} has its own copy of the validity gate again",
            )

    def test_a_manipulated_cell_must_carry_a_passing_audit(self):
        """The wave-9 hole: `w9shf` was scored by a gate that never read this."""
        import cell_validity
        shuffled = self.cell(temporal_condition="bin-shuffled",
                             temporal_audit={"counts_preserved": True,
                                             "relocated_fraction": 0.87})
        self.assertEqual(cell_validity.validity_problems(shuffled), [])

        no_audit = self.cell(temporal_condition="bin-shuffled")
        self.assertIn("temporal_audit missing for a manipulated cell",
                      cell_validity.validity_problems(no_audit))

        counts_moved = self.cell(temporal_condition="bin-shuffled",
                                 temporal_audit={"counts_preserved": False,
                                                 "relocated_fraction": 0.87})
        self.assertIn("counts not preserved",
                      cell_validity.validity_problems(counts_moved))

        # A "shuffle" that barely moved anything is the case the manipulation
        # check exists for: it would score as a shuffled arm while being
        # substantially the intact one.
        barely = self.cell(temporal_condition="bin-shuffled",
                           temporal_audit={"counts_preserved": True,
                                           "relocated_fraction": 0.49})
        self.assertTrue(any("relocated_fraction" in p
                            for p in cell_validity.validity_problems(barely)))

    def test_a_cell_that_ran_the_wrong_condition_is_caught(self):
        import cell_validity
        payload = self.cell(temporal_condition="intact")
        problems = cell_validity.validity_problems(payload, {"temporal": "bin-shuffled"})
        self.assertTrue(any("plan asked for" in p for p in problems), problems)

    def test_magnitude_warns_and_never_voids(self):
        """Voiding on magnitude would re-score a published run.

        The 2026-08-05 amendment's `rec+alif` cell peaked at 3.93e33 and was
        reported as a result. This gate must make that visible without
        retroactively discarding it.
        """
        import cell_validity
        marginal = self.cell(epoch_max_gradient_norm=[1e3, 3.93e33])
        self.assertEqual(cell_validity.validity_problems(marginal), [])
        self.assertTrue(any("five orders of f32 overflow" in w
                            for w in cell_validity.stability_warnings(marginal)))

        # The tier below: above anything recorded, not yet near overflow.
        loud = self.cell(epoch_max_gradient_norm=[1e3, 1e12])
        self.assertEqual(cell_validity.validity_problems(loud), [])
        self.assertTrue(any("exceeds every cell" in w
                            for w in cell_validity.stability_warnings(loud)))

        # And quiet cells stay quiet, or the notes would be noise.
        self.assertEqual(cell_validity.stability_warnings(self.cell()), [])

    def test_a_non_finite_norm_trace_is_not_silently_skipped(self):
        import cell_validity
        # JSON has no infinity literal, so a non-finite norm arrives as null.
        payload = self.cell(epoch_max_gradient_norm=[1.0, None, 2.0])
        problems = cell_validity.validity_problems(payload)
        self.assertTrue(any("non-finite" in p for p in problems), problems)

    #: Waves whose registered outcome is a completion RATE, so a voided cell is
    #: their measurement rather than a defect in them.
    #:
    #: Everything not listed here is expected to be wholly valid, which is the
    #: right default: a new wave that deliberately produces voided cells fails
    #: this test until its author adds it here and says why. Wave 13 is the
    #: first such wave, and splitting it out was forced by this test failing
    #: when it landed - it had conflated "no published verdict rests on a voided
    #: cell" with "no cell in these directories is ever voided", and only the
    #: first is the invariant worth having.
    COMPLETION_RATE_WAVES = ("w13rec",)

    #: Saturation is a property of the recurrent SUBSTRATE, not of a wave.
    #:
    #: Wave 25 ran the first manipulated recurrent cells in this campaign and
    #: one of them -- `rec+alif+attn`, `bin-shuffled`, seed 5170010 -- voided at
    #: `saturated_fraction=0.305`, which is the same failure mode that voided
    #: ten `w13rec` cells and that §3.7 reports. Exempting the whole WAVE would
    #: have been the easy fix and the wrong one: wave 25's feed-forward groups
    #: carry three of its four hypotheses, and they must stay wholly valid.
    #:
    #: So the exemption is by substrate. Every `ff+*` cell of every wave stays
    #: under this check. What protects a recurrent VERDICT is not this test but
    #: the analyser's seed-paired floor: a voided cell lowers n, and a contrast
    #: that falls under nine quadruples reads NOT EVALUABLE rather than being
    #: computed from what survived.
    def is_recurrent(self, payload) -> bool:
        return str(payload.get("arm", "")).startswith("rec")

    def campaign_cells(self):
        roots = [ROOT / "results" / "shd_attention_campaign_v1" / "cells",
                 ROOT / "results" / "shd_attention_campaign_v2"]
        for root in roots:
            for path in sorted(root.glob("*.json")):
                if path.name in ("manifest.json",) or path.name.startswith("plan"):
                    continue
                payload = json.loads(path.read_text())
                if "accuracy" not in payload:
                    continue
                yield path, payload

    def test_every_recorded_campaign_cell_still_passes(self):
        """The gate must void nothing a published verdict rests on.

        A gate that retroactively invalidates the record is not a hardening,
        it is a re-scoring, and it would need its own registration.
        """
        import cell_validity
        checked = 0
        for path, payload in self.campaign_cells():
            wave = path.name.split("__", 1)[0]
            if wave in self.COMPLETION_RATE_WAVES or self.is_recurrent(payload):
                continue
            self.assertEqual(cell_validity.validity_problems(payload), [],
                             f"{path.name} would now be voided")
            checked += 1
        self.assertGreater(checked, 600, f"only {checked} cells checked")

    def test_the_saturation_exemption_is_by_substrate_and_not_by_wave(self):
        """The exemption must not cover a feed-forward cell.

        Adding `w25mec` to COMPLETION_RATE_WAVES would have made this test pass
        by exempting three hypotheses' worth of feed-forward cells along with
        one recurrent one. This pins that it did not.
        """
        self.assertTrue(self.is_recurrent({"arm": "rec+alif+attn"}))
        self.assertTrue(self.is_recurrent({"arm": "rec+fixed"}))
        self.assertFalse(self.is_recurrent({"arm": "ff+fixed+attn"}))
        self.assertFalse(self.is_recurrent({"arm": "ff+fixed"}))
        self.assertFalse(self.is_recurrent({}))
        # and every feed-forward cell of the newest wave is still checked
        import cell_validity
        seen = 0
        for path, payload in self.campaign_cells():
            if path.name.startswith("w25mec__") and not self.is_recurrent(payload):
                self.assertEqual(cell_validity.validity_problems(payload), [],
                                 f"{path.name} would now be voided")
                seen += 1
        self.assertGreater(seen, 100, f"only {seen} wave-25 feed-forward cells checked")

    def test_wave_13_voided_exactly_the_cells_its_record_reports(self):
        """Wave 13's voided cells ARE its measurement, so they are pinned here.

        `RESULT_2026-08-23_W13_RECURRENT_STABILITY.md` reports ten voided cells,
        every one `rec+fixed` and every one on saturation. If the gate ever
        stopped voiding them the wave's completion table - and R-2's verdict -
        would silently change.
        """
        import cell_validity
        voided = []
        for path, payload in self.campaign_cells():
            if not path.name.startswith("w13rec"):
                continue
            problems = cell_validity.validity_problems(payload)
            if problems:
                voided.append((path.name, problems))
        self.assertEqual(len(voided), 10, f"wave 13 voided {len(voided)}, not 10")
        for name, problems in voided:
            self.assertIn("rec-fixed", name, "a voided wave-13 cell that is not rec+fixed")
            self.assertTrue(
                all("saturated_fraction" in p for p in problems),
                f"{name} voided for something other than saturation: {problems}",
            )

    def test_a_clipped_cell_cannot_be_read_as_an_unclipped_one(self):
        import cell_validity
        self.assertEqual(cell_validity.stability_warnings(self.cell()), [])
        clipped = self.cell(clipped_samples=17)
        self.assertTrue(any("clipping bound" in w
                            for w in cell_validity.stability_warnings(clipped)))






class AnalyserMeanTest(unittest.TestCase):
    """The three analyser `mean` copies, pinned as agreeing and as differing.

    Sixteen copies of `mean` across the Rust experiment binaries agreed on every
    non-empty input and disagreed only on the empty one, and which copy a binary
    carried decided whether a report said `0.0000` or `NaN`. The same shape
    exists here: three analysers define `mean`, and they part company on empty.

    They are not converged, because the difference is deliberate —
    `analyse_wave11`'s report tolerates an empty condition and says NaN, while
    the other two are called only where `load` has already refused a partial arm
    and should fail loudly if that ever stops being true. Pinning both directions
    is what keeps "deliberate" from decaying into "drifted".
    """

    def copies(self):
        import analyse_wave8
        import analyse_wave11
        import temporal_campaign_verdict
        return {
            "analyse_wave8": analyse_wave8.mean,
            "analyse_wave11": analyse_wave11.mean,
            "temporal_campaign_verdict": temporal_campaign_verdict.mean,
        }

    def test_they_agree_exactly_on_every_non_empty_input(self):
        copies = self.copies()
        for values in ([0.5], [0.1, 0.2, 0.35], [0.0, 1.0], [0.7062] * 12):
            results = {name: fn(values) for name, fn in copies.items()}
            first = next(iter(results.values()))
            for name, value in results.items():
                self.assertEqual(
                    value.hex() if isinstance(value, float) else value,
                    first.hex() if isinstance(first, float) else first,
                    f"{name} disagrees on {values}",
                )

    def test_they_differ_on_empty_and_that_is_deliberate(self):
        copies = self.copies()
        self.assertTrue(
            copies["analyse_wave11"]([]) != copies["analyse_wave11"]([]),
            "analyse_wave11.mean must return NaN for an empty condition",
        )
        for name in ("analyse_wave8", "temporal_campaign_verdict"):
            with self.assertRaises(ValueError, msg=f"{name} must refuse an empty arm"):
                copies[name]([])



#: Sentinel for a scripted AWS call that fails.
FAIL = object()


class Wave11AnalyserTest(unittest.TestCase):
    """Exercise the wave-11 analyser against synthetic cells.

    Written because freezing an analyser before the data did **not** make it
    correct. `analyse_wave11.py` was frozen before wave 11 launched, with two
    defects that would both have fired had the completion bar passed: it grouped
    on `surrogate_scale == 0.4` against an f32 field that records 0.400000006,
    and it keyed pairs on `cell["seed"]`, a field the emitted cell does not have
    and which the record had already flagged as missing.

    Neither ran, because the completion expectation failed first. That is luck,
    not process. An analyser has to be run against a fixture before the real
    cells land, and this is that fixture.
    """

    def cells(self, directory, spec):
        """Write synthetic cells with realistic field types.

        `surrogate_scale` is deliberately stored as the f32 value the instrument
        actually emits, and no `seed` field is written -- reproducing both traps
        rather than a tidy version of them.
        """
        for arm, scale, seed, accuracy in spec:
            stem = (f"w11rec__{arm.replace('+', '-')}__h256__e100__published-2ms"
                    f"__adjacent-sum-5__ss{scale}__s{seed}.json")
            (directory / stem).write_text(json.dumps({
                "arm": arm,
                "accuracy": accuracy,
                "non_finite_events": 0,
                "surrogate_scale": 0.400000006 if scale == 0.4 else 1.0,
            }))

    def run_analyser(self, spec):
        import analyse_wave11
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.cells(path, spec)
            original, analyse_wave11.CELLS = analyse_wave11.CELLS, path
            try:
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = analyse_wave11.main()
                return code, out.getvalue()
            finally:
                analyse_wave11.CELLS = original

    def full_grid(self):
        """24 cells: attention ahead by a constant 0.30 at every seed and scale."""
        spec = []
        for scale in (1.0, 0.4):
            for seed in range(5170001, 5170007):
                spec.append(("rec+alif", scale, seed, 0.45))
                spec.append(("rec+alif+attn", scale, seed, 0.75))
        return spec

    def test_the_scale_grouping_survives_an_f32_surrogate_scale(self):
        """The bug that would have made T4-3 a NaN. Both scale buckets must be
        populated from a field that records 0.400000006, not 0.4."""
        code, out = self.run_analyser(self.full_grid())
        self.assertEqual(code, 0)
        self.assertIn("**T4-3**", out)
        self.assertNotIn("nan", out.lower(),
                         "a scale bucket came back empty; the f32 grouping regressed")

    def test_pairing_works_without_a_seed_field_in_the_cell(self):
        """The bug that would have raised KeyError. Every planned pair must be
        found from the cell id alone."""
        code, out = self.run_analyser(self.full_grid())
        self.assertEqual(code, 0)
        self.assertIn("12/12 paired seeds agree in sign", out.replace("  ", " "),
                      f"pairing did not recover all 12 pairs:\n{out}")

    def test_a_short_wave_refuses_every_scientific_verdict(self):
        """The registered response to the completion bar, which is what actually
        fired on the real wave. It must refuse, and it must say so."""
        # 16 cells, below the registered bar of 18. The real wave landed 15.
        code, out = self.run_analyser(self.full_grid()[:16])
        self.assertEqual(code, 1)
        self.assertIn("NOT MET", out)
        self.assertIn("NOT EVALUABLE", out)
        for hypothesis in ("**T4-1**", "**T4-2**", "**T4-3**"):
            self.assertNotIn(f"{hypothesis} ", out.replace("T4-1, T4-2 and T4-3", ""),
                             f"{hypothesis} was evaluated on a short wave")

    def test_a_full_wave_with_no_effect_reports_not_supported(self):
        """The bar has to be able to say no. Identical arms must fail T4-2."""
        spec = [(arm, scale, seed, 0.45)
                for scale in (1.0, 0.4)
                for seed in range(5170001, 5170007)
                for arm in ("rec+alif", "rec+alif+attn")]
        code, out = self.run_analyser(spec)
        self.assertEqual(code, 0)
        self.assertIn("**T4-2**", out)
        self.assertIn("NOT SUPPORTED", out)


class ControlPlaneCallsAreBoundedTest(unittest.TestCase):
    """No campaign call may wait forever.

    GC4 sat at 0% CPU for two days on a read that never returned. The same
    shape lived in every `scripts/aws` helper: `subprocess.run(["aws", ...])`
    with no timeout, so a stalled connection would hang the campaign silently
    and with no output to say why.
    """

    AWS_DIR = Path(__file__).resolve().parent / "aws"

    #: `run_cell.py` runs the training itself, and is bounded by liveness rather
    #: than by clock: the slowest planned cell runs 14 hours, and
    #: `release_dead_claims.py` recovers an orphaned claim by asking the fleet
    #: which cells are genuinely running. A wall-clock bound there would kill
    #: real work to solve a problem that is already solved a better way.
    EXEMPT = {"run_cell.py": "training run; recovered by release_dead_claims liveness"}

    def source(self, name):
        return (self.AWS_DIR / name).read_text()

    def test_every_aws_cli_call_carries_a_timeout(self):
        unbounded = []
        for path in sorted(self.AWS_DIR.glob("*.py")):
            if path.name in self.EXEMPT:
                continue
            text = path.read_text()
            for match in re.finditer(r"subprocess\.run\(", text):
                window = text[match.start():match.start() + 400]
                head = window[: window.find(")\n") + 1] or window
                if "timeout=" not in head:
                    line = text[: match.start()].count("\n") + 1
                    unbounded.append(f"{path.name}:{line}")
        self.assertEqual(
            unbounded, [],
            f"these calls would wait forever: {unbounded}. Give each a timeout, "
            "or add it to EXEMPT with the reason it is bounded some other way.",
        )

    def test_the_exemption_still_describes_a_real_file(self):
        for name in self.EXEMPT:
            self.assertTrue((self.AWS_DIR / name).is_file(),
                            f"{name} is exempted but no longer exists; the "
                            "exemption is now hiding nothing and should go")

    def test_every_copy_of_the_budget_agrees(self):
        found = {}
        for path in sorted(self.AWS_DIR.glob("*.py")):
            match = re.search(r"^AWS_TIMEOUT_S = (\d+)", path.read_text(), re.M)
            if match:
                found[path.name] = int(match.group(1))
        self.assertGreaterEqual(len(found), 5, f"only {len(found)} helpers bound: {found}")
        self.assertEqual(len(set(found.values())), 1,
                         f"the copies disagree, so one of them is stale: {found}")

    def test_a_wedged_call_raises_instead_of_hanging(self):
        import importlib
        for name in ("collect", "teardown", "release_dead_claims"):
            module = importlib.import_module(name)

            def wedged(*a, **kw):
                raise subprocess.TimeoutExpired(["aws"], module.AWS_TIMEOUT_S)

            original, module.subprocess.run = module.subprocess.run, wedged
            try:
                with self.assertRaises(SystemExit) as caught:
                    module.aws("s3api", "list-objects-v2", "--bucket", "b")
                self.assertIn("did not answer", str(caught.exception))
            finally:
                module.subprocess.run = original


#: Frozen per-corpus validity of every archived cell, as
#: `campaign directory -> (cells, valid, digest over sorted "path:verdict")`.
#: Re-frozen 2026-08-25 after the 95 recovered Azure cells landed; the
#: pre-Azure corpora were re-derived at that point and stood at exactly their
#: previous 953 of 1671, so the move was additive and no verdict was re-scored.
#: See `AccuracyAndNonFiniteGateTest.test_the_archived_corpus_is_unaffected`.
CORPUS_BASELINE = {
    #: Landed 2026-09-04 with wave 26, the first corpus in the v3 bucket and on
    #: the 434d38c2 binary. 264 cells, 264 valid, 0 INVALID -- the whole wave, no
    #: failures. No archived verdict moved: the v1 and v2 entries below are
    #: unchanged and `git status` reports 0 modified and 0 deleted under both.
    #: See `RESULT_2026-09-04_W26_SATURATION_IS_REAL_AND_NOT_SPECIFIC.md`.
    #:
    #: Re-frozen 2026-09-05 on landing wave 27: 264 cells added, all valid.
    #: 264 -> 528 and 264 -> 528, both +264, so nothing that was valid became
    #: invalid and no archived verdict moved. The 264 wave-26 cells are still on
    #: disk and `git status` reports 0 modified and 0 deleted under v1 and v2.
    #: See `RESULT_2026-09-05_W27_THE_TIMESCALE_IS_261_MS.md`.
    #:
    #: Re-frozen 2026-09-06 on landing wave 28: 84 cells added, all valid.
    #: 528 -> 612 on both counts, so nothing that was valid became invalid and
    #: no archived verdict moved. 264 + 264 + 84 = 612 files on disk across
    #: waves 26, 27 and 28; git status reports 0 modified and 0 deleted under
    #: v1 and v2. Eleven of wave 28's cells are from a recovery run after a spot
    #: reclaim -- same binary, same plan entries, disclosed in the result.
    #: See `RESULT_2026-09-06_W28_THE_READ_OUT_SURVIVES_WHAT_THE_SUBSTRATE_CANNOT.md`.
    "shd_attention_campaign_v3":
        (612, 612, "d0b83a8c6df0cf71"),
    #: Landed 2026-09-09 with wave 29. 48 cells, 48 valid, 0 INVALID -- the
    #: whole wave, 0 failures, and every one of the 48 planned ids present with
    #: nothing unplanned beside it.
    #:
    #: A separate corpus rather than a v3 re-freeze, and that is the registered
    #: design rather than a filing choice: these cells were produced on
    #: `aarch64-apple-darwin`, not on the glibc fleet every other corpus here
    #: came from, so pooling them into v3 would put two libm implementations in
    #: one mean for any future analyser that reads the directory instead of
    #: filtering by wave tag. See
    #: `AMENDMENT_2026-09-07_WAVE_29_RUNS_ON_THE_LOCAL_PLATFORM.md` section 8.
    #:
    #: No archived verdict moved. v3 stays at (612, 612, "d0b83a8c6df0cf71")
    #: with 612 cell files on disk, and `git status` reports 0 modified and 0
    #: deleted under v1, v2, v3 and the pilot -- nothing was re-scored, because
    #: nothing that was already judged was touched.
    #: See `RESULT_2026-09-09_W29_THE_ASYMMETRY_HAS_ITS_OWN_BAR.md`.
    "shd_attention_wave29_local":
        (48, 48, "af9774622512eb80"),
    "azure-d32l4-scope-v1":
        (95, 89, "8ecbe278f54b127f"),
    "equivalence_2026-08-22":
        (9, 9, "4bc73f151a70148e"),
    "shd_attention_campaign_v1":
        (528, 528, "3b49c49ce8954939"),
    #: Re-frozen 2026-08-27 on landing waves 15-17: 224 cells added, all valid.
    #: 283 -> 507 and 273 -> 497, so the ten invalid cells are the same ten
    #: `w13rec` cells as before and no archived verdict moved. See
    #: `RESULT_2026-08-27_W15_17_THE_COLLAPSE_IS_A_THRESHOLD.md`.
    #:
    #: Re-frozen again 2026-08-28 on landing waves 18-19: 112 cells added, all
    #: valid. 507 -> 619 and 497 -> 609, both +112, so the ten invalid are still
    #: the same ten `w13rec` cells and no archived verdict moved. `git status`
    #: showed 0 modified and 0 deleted under this corpus, which is the direct
    #: form of the same statement.
    #:
    #: ONLY SETTLED WAVES ARE LANDED HERE. Waves 20 and 21 were in flight and
    #: their cells were collected and then removed: the wave-20 analyser's
    #: pre-flight tests run against an EMPTY results directory precisely so the
    #: analyser falls back to this archive, and they assert it reproduces the
    #: published ten-pair pilot. Landing a partial wave 20 here made the archive
    #: contain the thing those tests exist to check the analyser against, and
    #: three of them failed. The archive means "waves that are done".
    #: Re-frozen 2026-08-28 on wave 20 settling 80/80 (74 complete, 6 diverged):
    #: 74 cells added, all valid. 619 -> 693 and 609 -> 683, both +74, so the
    #: ten invalid are still the same ten `w13rec` cells. 0 modified and 0
    #: deleted. Wave 21 is still in flight and is not landed here.
    #:
    #: Re-frozen 2026-08-29 on wave 21 settling 168/168 with zero divergences
    #: and zero voided cells: 168 cells added, all valid. 693 -> 861 and
    #: 683 -> 851, both +168, so the ten invalid are still the same ten
    #: `w13rec` cells and no archived verdict moved. 0 modified and 0 deleted
    #: under this corpus. See
    #: `RESULT_2026-08-29_W21_THE_MECHANISM_TRAVELS_BUT_ITS_SIZE_DOES_NOT.md`.
    #: Re-frozen 2026-08-30 on landing waves 22-23: 288 cells added, all valid.
    #: 861 -> 1149 and 851 -> 1139, both +288, so the ten invalid are still the
    #: same ten `w13rec` cells and no archived verdict moved. Checked as an
    #: ADDITION rather than assumed to be one: every tracked cell under this
    #: corpus was diffed against HEAD and zero changed validity.
    #:
    #: These are the first cells in the corpus produced by a binary that checks
    #: its evaluation forward for finiteness, and every one carries
    #: `non_finite_forward: 0`. Wave 22 is still in flight; only its settled
    #: cells are here, and the rest land on the next freeze.
    #: Re-frozen 2026-08-30 on landing wave 23 and wave 22's settled cells: 288
    #: added, all valid. 861 -> 1149 and 851 -> 1139, both +288, so the ten
    #: invalid are still the same ten `w13rec` cells and no archived verdict
    #: moved. Checked as an ADDITION rather than assumed to be one: every
    #: tracked cell under this corpus was diffed against HEAD and zero changed
    #: validity, and exactly 288 files are new.
    #:
    #: These are the first cells in the corpus produced by a binary that checks
    #: its evaluation forward for finiteness, and every one carries
    #: `non_finite_forward: 0`.
    #:
    #: Re-frozen 2026-09-01 on wave 22 completing: 288 attention cells added,
    #: all valid. 1149 -> 1437 and 1139 -> 1427, both +288, so the ten invalid
    #: are still the same ten `w13rec` cells and no archived verdict moved. No
    #: tracked cell file was modified, so this is an addition and not a
    #: re-scoring. See
    #: `RESULT_2026-09-01_W22_THE_MECHANISM_AT_EVERY_OPERATING_POINT.md`.
    #:
    #: Re-frozen 2026-09-02 on wave 24 completing: 336 cells added, all valid.
    #: 1437 -> 1773 and 1427 -> 1763, both +336, so the ten invalid are still
    #: the same ten `w13rec` cells -- enumerated, not inferred from the count --
    #: and no archived verdict moved. An addition, not a re-scoring. See
    #: `RESULT_2026-09-02_W24_ORDER_SYNCHRONY_AND_BUDGET.md`.
    #:
    #: Re-frozen 2026-09-03 MID-WAVE, and it will be re-frozen again when wave
    #: 25 finishes. The wave's fleet was reclaimed by AWS spot at 525 of 888
    #: cells, those 525 were collected during the recovery, and leaving the gate
    #: red until the wave completes would mean citing numbers against a failing
    #: record. Each freeze is a true statement about its own commit.
    #:
    #: 1773 -> 2298 and 1763 -> 2287: +525 and +524. The one cell that did NOT
    #: add to the valid count is
    #: `w25mec__rec-alif-attn__...__bin-shuffled__ss0.4__s5170010`, voided at
    #: `saturated_fraction=0.305` -- the first manipulated recurrent cell in the
    #: campaign to saturate, the same failure mode as the ten `w13rec` cells.
    #: It lowers H25-1's `bin-shuffled` quadruples from 12 to 11, above the
    #: analyser's floor of 9, so the verdict is still computed rather than
    #: rescued. Enumerated, not inferred from the count.
    #:
    #: Re-frozen 2026-09-03 on wave 25 COMPLETING: 2298 -> 2651 and 2287 -> 2640,
    #: both +353, so the mid-wave freeze above was the same corpus plus the 353
    #: cells the relaunched fleet produced. The invalid set is unchanged from
    #: that freeze -- the ten `w13rec` cells and the one saturated `w25mec`
    #: recurrent cell, enumerated rather than inferred. An addition, not a
    #: re-scoring. Wave 25's ten FAILED cells are absent from the corpus
    #: entirely: the instrument aborted them on a non-finite training value
    #: rather than writing a poisoned record, so they are counted in the wave's
    #: result and not here. See
    #: `RESULT_2026-09-03_W25_THE_MECHANISM_WHERE_IT_WAS_UNMEASURED.md`.
    "shd_attention_campaign_v2":
        (2651, 2640, "384d6927f4053a2d"),
    "shd_attention_pilot_v1":
        (15, 15, "80f968419a71ef75"),
    "shd_instrument_v1":
        (2, 0, "f775e3a9a81a6076"),
    "shd_instrument_v2":
        (2, 0, "d4c60ea1943ff78e"),
    "shd_instrument_v3":
        (2, 0, "9d7b0d15e0aea17a"),
    #: Re-frozen 2026-08-29 after running Gate F against the guarded binary
    #: (`DEFECT_2026-08-29_THE_EVALUATION_FORWARD_WAS_NEVER_CHECKED.md`).
    #: 830 -> 835 and 128 -> 133, both +5: Gate F wrote replay artefacts for
    #: five cells it had not previously replayed, and every one is valid.
    #:
    #: This is an ADDITION, not a re-scoring, and it was checked as one rather
    #: than assumed: every tracked cell under this corpus was diffed against
    #: HEAD and **zero** changed validity. That is the distinction this test
    #: exists to make, so it is the distinction that was measured before the
    #: numbers below were touched.
    #:
    #: The added files are Gate F's own output under `gate-f-rust/`, which are
    #: byte-identical replays of archived cells by construction -- that is what
    #: its PASS means. They land in this corpus because the scan above matches
    #: any `shd-cal-cell*` schema anywhere under `results/`.
    "shd_instrument_v4":
        (835, 133, "bc0c4c474d2178e0"),
    #: Landed 2026-11-10 with the train-cell kernel profile. These 19 files are
    #: not campaign cells: one profiled cell (`head/`) and the ABBA timing runs
    #: (`abba3/`, `abba4/`) of the same 2-epoch ff+fixed+attn d32/L4 cell, kept
    #: so the cycle counts in its README can be recomputed. They match the scan
    #: above only because they carry the cell schema. All 19 valid; a new key,
    #: so no archived verdict moved (the v1-v4 entries are unchanged).
    "train_cell_kernel_2026-11-10":
        (19, 19, "c3c0531ac406d676"),
    #: Landed 2026-11-11 in 85f100d with the fast-numerics bridge prereg: the
    #: spike record, not campaign cells. Of its 119 cells, 37 are invalid
    #: (`classes_predicted`; 4 also `majority_prediction`). No cell carries a
    #: `numerics` key, because the spike binaries predate the field, so the scan
    #: reads all 119 as exact. By their run scripts, 21 are blas (s2/aa_* x6,
    #: abba1 x4, abba2 x2, o_blas1, v1 x4, v3 x4) and 20 fma or fma-split
    #: (s1/aa x8 and the 12 `var` cells of abba_attn_fma, abba_base_fma and
    #: abba_attn_split). The `r4` cells in those abba_* directories are exact,
    #: so neither file names nor directory names give the mode. This row pins
    #: the state as it stands, pending the owner's decision (ft-ef3b7a9d).
    #: Labelling in place is not just a re-record: `fma` is not an allowed
    #: numerics value, so a cell labelled fma becomes invalid, and a mixed
    #: corpus fails the one-mode-per-corpus check. A new key, so no archived
    #: verdict moved.
    "fast_numerics_spike_2026-11-11":
        (119, 82, "c8df2daf172b6481"),
}


class WorkerRolePolicyTest(unittest.TestCase):
    """The worker role must grant the bucket THIS launch uses.

    `ensure_role` returned as soon as the instance profile existed, which is
    right for the profile and wrong for the policy attached to it: the policy
    names a bucket, and it went on naming whichever bucket the profile was first
    created for.

    On 2026-08-30 wave 22 launched into a second bucket -- deliberately, to
    leave the original pinned binary untouched -- and both c7g.16xlarge came up
    unable to fetch `bootstrap.sh`. S3 answered 403, the instance wrote the XML
    error body to /tmp/bootstrap.sh, and bash tried to run it. cloud-init
    finished in 7.6 seconds; the instances sat idle until terminated by hand.
    The launch printed "instance profile ... exists" and "2 instance(s)" and
    both were true, which is why nothing caught it.
    """

    def _ensure_role(self, bucket, profile_exists):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "launch_mod", ROOT / "scripts/aws/launch.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        calls = []

        def handler(argv):
            calls.append(argv)
            if "get-instance-profile" in argv:
                return (0 if profile_exists else 1), "{}", ""
            return 0, "{}", ""

        mod.time.sleep = lambda _s: None
        fake = FakeAws(handler)
        buf = io.StringIO()
        original, mod.subprocess.run = mod.subprocess.run, fake
        try:
            with contextlib.redirect_stdout(buf):
                mod.ensure_role(bucket)
        finally:
            mod.subprocess.run = original
        return calls

    def test_an_existing_profile_still_gets_its_policy_rescoped(self):
        calls = self._ensure_role("bucket-two", profile_exists=True)
        puts = [c for c in calls if "put-role-policy" in c]
        self.assertEqual(len(puts), 1,
                         "an existing profile skipped put-role-policy; workers "
                         "would keep the previous bucket's grant")
        document = puts[0][puts[0].index("--policy-document") + 1]
        self.assertIn("arn:aws:s3:::bucket-two", document)

    def test_a_fresh_profile_gets_the_policy_too(self):
        calls = self._ensure_role("bucket-one", profile_exists=False)
        puts = [c for c in calls if "put-role-policy" in c]
        self.assertEqual(len(puts), 1)
        self.assertIn("arn:aws:s3:::bucket-one",
                      puts[0][puts[0].index("--policy-document") + 1])

    def test_the_policy_names_exactly_one_bucket(self):
        """Least-privilege: re-scoping, not accumulating. A policy that grew a
        bucket per launch would end up granting every campaign at once."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "launch_mod", ROOT / "scripts/aws/launch.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        document = json.loads(mod.bucket_policy("only-this-one"))
        resources = document["Statement"][0]["Resource"]
        self.assertEqual(sorted(resources), [
            "arn:aws:s3:::only-this-one", "arn:aws:s3:::only-this-one/*"])


class AccuracyAndNonFiniteGateTest(unittest.TestCase):
    """The gate must read the field every published number comes from.

    `accuracy` was the one measurement `validity_problems` never looked at, so a
    cell carrying NaN, null, 2.0 or the string "0.83" scored as valid. And every
    other gate is a comparison, so NaN passed those too: comparisons against NaN
    are false, and `json.loads` accepts the bare `NaN` token the Rust instrument
    would emit for a 0/0 denominator. A cell whose diagnostics were entirely NaN
    was indistinguishable from a clean one.
    """

    def setUp(self):
        import cell_validity

        self.gate = cell_validity
        # A cell that the gate accepts, so a rejection below is attributable to
        # the field under test and not to the fixture.
        self.cell = {
            "schema": "shd-cal-cell-v1",
            "mechanical_status": "COMPLETE",
            "non_finite_events": 0,
            "classes_predicted": 20,
            "majority_prediction": 0.10,
            "silent_fraction": 0.0,
            "saturated_fraction": 0.0,
            "accuracy": 0.83,
            "temporal_condition": "intact",
        }
        self.assertEqual(self.gate.validity_problems(self.cell), [],
                         "the fixture must start valid or these checks prove nothing")

    def test_accuracy_must_be_a_finite_number_in_range(self):
        for bad in (float("nan"), float("inf"), -float("inf"), 2.0, -0.3, None,
                    "0.83", True, [0.83]):
            cell = dict(self.cell, accuracy=bad)
            self.assertTrue(
                self.gate.validity_problems(cell),
                f"accuracy={bad!r} was accepted; every published number is "
                "computed from this field",
            )

    def test_a_nan_diagnostic_cannot_pass_a_comparison_gate(self):
        for field in ("majority_prediction", "silent_fraction",
                      "saturated_fraction", "non_finite_events",
                      "classes_predicted"):
            cell = dict(self.cell, **{field: float("nan")})
            problems = self.gate.validity_problems(cell)
            self.assertTrue(problems, f"{field}=NaN passed the gate")
            self.assertIn("not finite", " ".join(problems))

    def test_the_bare_nan_token_really_does_parse(self):
        # If this ever stops being true the gate above is guarding nothing, and
        # the test should be retired rather than left as decoration.
        value = json.loads('{"accuracy": NaN}')["accuracy"]
        self.assertNotEqual(value, value, "json no longer yields NaN for the bare token")

    def test_a_wholly_nan_cell_is_rejected(self):
        cell = dict(self.cell)
        for field in ("majority_prediction", "silent_fraction",
                      "saturated_fraction", "accuracy"):
            cell[field] = float("nan")
        self.assertTrue(self.gate.validity_problems(cell))

    def test_the_archived_corpus_is_unaffected(self):
        """Hardening a gate must not re-score work that was already judged.

        The first version of this check asserted one number — 953 valid of 1671
        — across the whole of `results/`. It fired on 2026-08-25, and not for
        the reason it was written: the 95 recovered Azure cells had landed, so
        the totals moved to 1042 of 1766 while **not one archived verdict had
        changed**. A count cannot tell a re-scoring from an addition, which is
        the one distinction this check exists to make.

        So the invariant is per-corpus and per-cell: every campaign directory
        carries its cell count, its valid count, and a digest over the sorted
        `path:verdict` pairs inside it. Re-scoring any archived cell moves that
        corpus's digest. Landing a new campaign adds a *new* key, which fails
        loudly with the line to paste — an addition stays a deliberate,
        reviewed act rather than silent drift, and it no longer looks like the
        defect.
        """
        root = Path(__file__).resolve().parent.parent / "results"
        observed = collections.defaultdict(list)
        cells_by_corpus = collections.defaultdict(list)
        for path in sorted(root.rglob("*.json")):
            try:
                cell = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if not (isinstance(cell, dict)
                    and str(cell.get("schema", "")).startswith("shd-cal-cell")):
                continue
            rel = path.relative_to(root)
            valid = not self.gate.validity_problems(cell)
            observed[rel.parts[0]].append((str(rel), valid))
            cells_by_corpus[rel.parts[0]].append((str(rel), cell))

        # One arithmetic per corpus directory, and it is the one the directory
        # is named for: an exact corpus never holds a blas cell, a `*_blas`
        # corpus never an exact one. Archived corpora carry no `numerics` at
        # all, which is exact, so this passes on all of them today.
        mixed = [problem for corpus, held in sorted(cells_by_corpus.items())
                 for problem in self.gate.corpus_homogeneity_problems(corpus, held)]
        self.assertFalse(mixed, "corpus numerics are not homogeneous:\n  "
                         + "\n  ".join(mixed))

        total = sum(len(rows) for rows in observed.values())
        self.assertGreater(total, 1000, "the corpus scan found almost nothing; "
                                        "the root is wrong and this test is vacuous")
        # Refuse a vacuous pass the other way: if a corpus disappears, an
        # unchanged digest on the survivors must not read as "nothing moved".
        missing = sorted(set(CORPUS_BASELINE) - set(observed))
        self.assertFalse(missing, f"archived corpora vanished from results/: {missing}")

        for corpus, rows in sorted(observed.items()):
            rows.sort()
            digest = hashlib.sha256(
                "\n".join(f"{name}:{int(valid)}" for name, valid in rows).encode()
            ).hexdigest()[:16]
            count, n_valid = len(rows), sum(valid for _, valid in rows)
            if corpus not in CORPUS_BASELINE:
                self.fail(
                    f"new cell corpus {corpus!r} ({n_valid} valid of {count}). "
                    "Landing cells is allowed; doing it silently is not. Verify "
                    "no archived verdict moved, then add to CORPUS_BASELINE:\n"
                    f'    "{corpus}":\n        ({count}, {n_valid}, "{digest}"),'
                )
            expected = CORPUS_BASELINE[corpus]
            if (count, n_valid, digest) == expected:
                continue
            now_invalid = [name for name, valid in rows if not valid]
            self.fail(
                f"{corpus}: {n_valid} valid of {count} (digest {digest}), "
                f"baseline {expected[1]} of {expected[0]} (digest {expected[2]}). "
                "The gate has re-scored the archived record, or cells were added "
                "to an existing corpus without re-freezing it. Invalid now:\n  "
                + "\n  ".join(now_invalid[:20])
                + (f"\n  ... and {len(now_invalid) - 20} more"
                   if len(now_invalid) > 20 else "")
            )



class NumericsValidityTest(unittest.TestCase):
    """`numerics` is exact or blas, blas names its platform, corpora do not mix.

    Exact and blas cells agree only to rounding, so a corpus that pooled them
    would score two arithmetics under one verdict. The scan in
    `AccuracyAndNonFiniteGateTest.test_the_archived_corpus_is_unaffected` runs
    the homogeneity rule over every archived corpus; these pin the rule itself.
    """

    def setUp(self):
        import cell_validity

        self.gate = cell_validity
        self.cell = {
            "schema": "shd-cal-cell-v1",
            "mechanical_status": "COMPLETE",
            "non_finite_events": 0,
            "classes_predicted": 20,
            "majority_prediction": 0.10,
            "silent_fraction": 0.0,
            "saturated_fraction": 0.0,
            "accuracy": 0.83,
            "temporal_condition": "intact",
        }
        self.platform = "macOS 26.1 (25B78)"

    def blas(self, **extra):
        return dict(self.cell, numerics="blas", numerics_platform=self.platform, **extra)

    def test_absent_exact_and_a_platformed_blas_are_valid(self):
        for cell in (self.cell, dict(self.cell, numerics="exact"), self.blas()):
            self.assertEqual(self.gate.validity_problems(cell), [], cell)

    def test_an_unknown_or_mistyped_numerics_is_invalid(self):
        for bad in ("fast", "BLAS", "", None, 1, True, ["blas"]):
            problems = self.gate.validity_problems(dict(self.cell, numerics=bad))
            self.assertTrue(any("numerics" in p for p in problems), (bad, problems))

    def test_blas_without_a_platform_is_invalid(self):
        for platform in (None, "", "   ", 26, ["macOS"]):
            cell = dict(self.cell, numerics="blas", numerics_platform=platform)
            problems = self.gate.validity_problems(cell)
            self.assertTrue(any("numerics_platform" in p for p in problems),
                            (platform, problems))
        absent = dict(self.cell, numerics="blas")
        self.assertTrue(self.gate.validity_problems(absent))

    def test_exact_does_not_need_a_platform(self):
        self.assertEqual(self.gate.numerics_problems(dict(self.cell, numerics="exact")), [])

    def test_a_homogeneous_exact_corpus_is_clean(self):
        held = [("a.json", self.cell), ("b.json", dict(self.cell, numerics="exact"))]
        self.assertEqual(self.gate.corpus_homogeneity_problems("shd_wave", held), [])

    def test_a_homogeneous_blas_corpus_is_clean(self):
        held = [("a.json", self.blas()), ("b.json", self.blas())]
        self.assertEqual(self.gate.corpus_homogeneity_problems("shd_wave_blas", held), [])

    def test_a_blas_cell_in_an_exact_corpus_is_reported(self):
        held = [("a.json", self.cell), ("b.json", self.blas())]
        problems = self.gate.corpus_homogeneity_problems("shd_wave", held)
        self.assertTrue(any("mixed numerics" in p for p in problems), problems)
        self.assertTrue(any("'blas'" in p and "b.json" in p for p in problems), problems)

    def test_an_all_blas_cell_set_in_an_exact_named_corpus_is_reported(self):
        """Homogeneous but under the wrong name: still not an exact corpus."""
        problems = self.gate.corpus_homogeneity_problems("shd_wave", [("a.json", self.blas())])
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("name says 'exact'", problems[0])

    def test_an_exact_cell_in_a_blas_named_corpus_is_reported(self):
        held = [("a.json", self.blas()), ("b.json", self.cell)]
        problems = self.gate.corpus_homogeneity_problems("shd_wave_blas", held)
        self.assertTrue(any("mixed numerics" in p for p in problems), problems)
        self.assertTrue(any("b.json" in p and "'exact'" in p for p in problems), problems)

    def test_an_invalid_numerics_is_not_silently_counted_as_exact(self):
        held = [("a.json", self.cell), ("b.json", dict(self.cell, numerics="fast"))]
        problems = self.gate.corpus_homogeneity_problems("shd_wave", held)
        self.assertTrue(any("'fast'" in p for p in problems), problems)

    def test_corpus_naming_rule(self):
        self.assertEqual(self.gate.expected_corpus_numerics("shd_attention_wave30_blas"), "blas")
        self.assertEqual(self.gate.expected_corpus_numerics("shd_attention_wave29_local"), "exact")
        self.assertEqual(self.gate.expected_corpus_numerics("blas_study"), "exact")


class ClipDenominatorMirrorsTheBinary(unittest.TestCase):
    """`cell_validity.TRAIN_BATCH_SIZE` duplicates a Rust constant.

    The binary is pinned across every wave of this campaign, so it cannot be
    rebuilt to emit its own step count, and a percentage computed against a
    guessed denominator is worse than no percentage. The duplicate is therefore
    checked against the source it mirrors.
    """

    def test_the_python_batch_size_equals_the_rust_one(self):
        import cell_validity
        src = (ROOT / "binn-lab/experiments/shd_instrument.rs").read_text()
        match = re.search(r"let batch_size = (\d+)usize;", src)
        self.assertIsNotNone(
            match, "the Rust batch-size binding moved or was renamed; the "
                   "mirrored constant can no longer be checked")
        self.assertEqual(int(match.group(1)), cell_validity.TRAIN_BATCH_SIZE)

    def test_a_cell_without_the_fields_gets_no_invented_denominator(self):
        """No epochs / n_train means no percentage, not a plausible one."""
        import cell_validity
        self.assertIsNone(cell_validity.total_optimiser_steps({"clipped_steps": 5}))
        self.assertIsNone(cell_validity.total_optimiser_steps(
            {"epochs": 400, "n_train": 0}))
        warnings = cell_validity.stability_warnings(
            {"clipped_steps": 5, "epochs": None, "n_train": None})
        row = next(w for w in warnings if "clipping bound" in w)
        self.assertIn("5 batch step(s)", row)
        self.assertNotIn("%", row)

    def test_the_denominator_is_reported_when_the_cell_carries_it(self):
        import cell_validity
        self.assertEqual(
            cell_validity.total_optimiser_steps({"epochs": 400, "n_train": 8156}),
            12800)
        warnings = cell_validity.stability_warnings(
            {"clipped_steps": 96, "epochs": 400, "n_train": 8156})
        self.assertIn("96 of 12,800 (0.75%)",
                      next(w for w in warnings if "clipping bound" in w))



class TheSameArmReproducesAcrossWaves(unittest.TestCase):
    """H16 builds one ladder from rungs measured in four different waves.

    h128 comes from `w1`, h512 and h1024 from `w3wid`/`w8wid`, and h256/h384/
    h768 from `w16lad`. Comparing gains across those rungs assumes an arm
    measured in one wave is the same arm measured in another -- the instrument
    is deterministic and the binary is pinned, so it should be byte-identical.
    That was assumed rather than checked until 2026-08-27.

    Two arms exist in two waves at once, which is what makes the assumption
    testable at all: `ff-fixed h128` and `ff-fixed-attn h128 d32l1`, in both
    `w1` and `w3wid`. If either ever diverges, every cross-wave comparison in
    the campaign -- H16's ladder above all -- is measuring wave as well as
    width.
    """

    ANCHOR = "published-2ms__adjacent-sum-5"
    FIELDS = ("accuracy", "mean_loss", "mean_gradient_norm", "mean_update_rms",
              "mean_firing_rate", "majority_prediction", "classes_predicted",
              "non_finite_events", "tail_loss_improvement", "epoch_mean_loss",
              "epoch_mean_gradient_norm", "epoch_max_gradient_norm",
              "epoch_max_gradient_step")

    def arm(self, stem):
        cells = {}
        for root in (ROOT / "results/shd_attention_campaign_v1/cells",
                     ROOT / "results/shd_attention_campaign_v2"):
            for path in root.glob(f"{stem}__s*.json"):
                cells[int(path.stem.split("__s")[-1])] = json.loads(path.read_text())
        return cells

    def assert_arms_identical(self, stem_a, stem_b):
        a, b = self.arm(stem_a), self.arm(stem_b)
        shared = sorted(set(a) & set(b))
        self.assertGreaterEqual(
            len(shared), 12,
            f"{stem_a} and {stem_b} no longer overlap on twelve seeds; the "
            f"cross-wave assumption became untestable rather than false, which "
            f"is the outcome this test exists to make visible")
        differing = [
            s for s in shared
            if any(repr(a[s].get(f)) != repr(b[s].get(f)) for f in self.FIELDS)
        ]
        self.assertEqual(
            differing, [],
            f"{len(differing)} of {len(shared)} seeds differ between {stem_a} "
            f"and {stem_b}; every cross-wave comparison in the campaign is "
            f"measuring wave as well as the axis under study")

    def test_the_rate_arm_is_identical_in_w1_and_w3wid(self):
        self.assert_arms_identical(
            f"w1__ff-fixed__h128__e400__{self.ANCHOR}",
            f"w3wid__ff-fixed__h128__e400__{self.ANCHOR}")

    def test_the_attention_arm_is_identical_in_w1_and_w3wid(self):
        self.assert_arms_identical(
            f"w1__ff-fixed-attn__h128__e400__{self.ANCHOR}__d32l1",
            f"w3wid__ff-fixed-attn__h128__e400__{self.ANCHOR}__d32l1")

    def test_the_comparison_can_fail(self):
        """The check itself, negatively tested: a one-ulp change must be caught.
        Without this the two tests above would pass on any implementation that
        compared nothing."""
        a = self.arm(f"w1__ff-fixed__h128__e400__{self.ANCHOR}")
        if not a:
            self.skipTest("archived w1 rate cells absent")
        seed = sorted(a)[0]
        left = a[seed]
        right = dict(left)
        right["accuracy"] = left["accuracy"] + 1e-9
        self.assertTrue(
            any(repr(left.get(f)) != repr(right.get(f)) for f in self.FIELDS),
            "the field comparison would not notice a changed accuracy")



class TheFleetActuallyShutsDown(unittest.TestCase):
    """`bootstrap.sh` ended in a bare `wait`, and never reached its shutdown.

    The provenance loop that ships the host log to S3 is an infinite background
    job. A bare `wait` waits for every background job, so it blocked on that
    loop forever and `shutdown -h now` was unreachable. Four c7g.16xlarge sat at
    load 0.02 for hours after waves 15-17 finished, and every campaign before it
    had done the same without anyone noticing -- the instances were always
    terminated by hand, so "self-terminating" was never observed to be false.

    Both halves are tested: the pattern must terminate, and the OLD pattern must
    NOT, because a test that passes on the buggy version tests nothing.
    """

    SHUTDOWN_TIMEOUT = 10

    def harness(self, wait_line: str) -> str:
        return (
            "#!/usr/bin/env bash\n"
            "set -uo pipefail\n"
            "( while true; do sleep 0.2; done ) &\n"
            "PROVENANCE_PID=$!\n"
            "WORKER_PIDS=()\n"
            "for slot in 1 2 3; do ( sleep 0.3 ) & WORKER_PIDS+=(\"$!\"); done\n"
            f"{wait_line}\n"
            "kill \"$PROVENANCE_PID\" 2>/dev/null || true\n"
            "echo SHUTDOWN\n"
        )

    def run_harness(self, wait_line: str):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "h.sh"
            path.write_text(self.harness(wait_line))
            try:
                proc = subprocess.run(["bash", str(path)], capture_output=True,
                                      text=True, timeout=self.SHUTDOWN_TIMEOUT)
                return proc.stdout
            except subprocess.TimeoutExpired:
                return None

    def test_waiting_on_the_worker_pids_reaches_shutdown(self):
        out = self.run_harness('wait "${WORKER_PIDS[@]}"')
        self.assertIsNotNone(out, "the fixed pattern still hangs")
        self.assertIn("SHUTDOWN", out)

    def test_a_bare_wait_never_reaches_shutdown(self):
        """The negative half. If this ever passes, the test above is vacuous."""
        self.assertIsNone(
            self.run_harness("wait"),
            "a bare `wait` returned even with an infinite background job, so "
            "this test can no longer tell the fixed pattern from the broken one")

    def test_bootstrap_waits_on_the_worker_pids(self):
        text = (ROOT / "scripts/aws/bootstrap.sh").read_text()
        self.assertIn('wait "${WORKER_PIDS[@]}"', text)
        self.assertNotIn("\nwait\n", text,
                         "bootstrap.sh has a bare `wait` again; it will block on "
                         "the provenance loop and never shut the instance down")
        # The shutdown must still be reachable at all, not merely unblocked.
        self.assertIn("shutdown -h now", text)
        self.assertLess(text.index('wait "${WORKER_PIDS[@]}"'),
                        text.rindex("shutdown -h now"),
                        "the wait must precede the shutdown it gates")

    def test_the_provenance_loop_is_killed_before_shutdown(self):
        """Otherwise the final log ship races a loop still writing the object."""
        text = (ROOT / "scripts/aws/bootstrap.sh").read_text()
        self.assertIn('kill "$PROVENANCE_PID"', text)
        self.assertLess(text.index('kill "$PROVENANCE_PID"'),
                        text.rindex("shutdown -h now"))



class TheCostEstimateCarriesItsBias(unittest.TestCase):
    """`estimate_cost.py` over-predicts, and used to say so nowhere.

    Its calibration is an extrapolation from two single-core measurements on a
    laptop. Checked against the cells this campaign actually produced it is
    1.6x-5.1x high, worst at the widest arms, and reaching its predicted numbers
    would require a parallel efficiency above 100%. Quoted without that context
    it produced a "~6 h" ETA against 14 h of remaining work.

    The fix is not new coefficients -- `wall_secs` is wall time under four-way
    co-scheduling and cannot recalibrate anything (see the result document's
    section 8). The fix is that the prediction now travels with its measured
    bias, and that a MISSING corpus says so instead of printing a bare estimate
    that looks checked.
    """

    def report(self, *args):
        import estimate_cost
        return estimate_cost.calibration_report(*args)

    def setUp(self):
        sys.path.insert(0, str(ROOT / "scripts" / "aws"))

    def test_the_report_names_configurations_and_a_ratio(self):
        lines = self.report(16 * 0.49)
        text = "\n".join(lines)
        self.assertNotIn("UNAVAILABLE", text,
                         "the calibration corpus is not readable; the estimate "
                         "would print unchecked")
        self.assertIn("median over-prediction", text)
        self.assertIn("ff-fixed-attn h1024 d32l4", text)

    def test_the_model_is_still_over_predicting(self):
        """Not a bar to hold, a fact to keep visible. If this ever fails the
        model was recalibrated and the result document's section 9 is stale."""
        import re
        text = "\n".join(self.report(16 * 0.49))
        median = float(re.search(r"median over-prediction ([\d.]+)x", text).group(1))
        self.assertGreater(median, 1.0,
                           "the model no longer over-predicts; RESULT_2026-08-27 "
                           "section 9 and this test both need rewriting")

    def test_a_missing_corpus_is_announced_not_skipped(self):
        """A calibration that could not run must never look like one that ran."""
        import estimate_cost
        original = estimate_cost.CALIBRATION_ROOT
        try:
            estimate_cost.CALIBRATION_ROOT = "results/no-such-corpus"
            text = "\n".join(self.report(16 * 0.49))
        finally:
            estimate_cost.CALIBRATION_ROOT = original
        self.assertIn("CALIBRATION UNAVAILABLE", text)
        self.assertIn("UNCHECKED", text)
        self.assertNotIn("median over-prediction", text)

    def test_the_estimator_prints_the_report(self):
        """The report existing is not the same as it being shown."""
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text(json.dumps([{
                "id": "probe__ff-fixed-attn__h1024__e400__published-2ms"
                      "__adjacent-sum-5__d32l4__s5170001",
                "wave": "probe", "arm": "ff+fixed+attn", "hidden": 1024,
                "epochs": 400, "contract": "published-2ms",
                "geometry": "adjacent-sum-5", "attn_dim": 32, "attn_layers": 4,
            }]))
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts/aws/estimate_cost.py"),
                 str(plan), "--vcpus", "256", "--threads-per-cell", "16"],
                capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("median over-prediction", proc.stdout)
        self.assertIn("estimated wall time", proc.stdout)



class ControlsAreScheduledBeforeTreatments(unittest.TestCase):
    """A gain needs both arms, so a schedule that finishes every treatment
    first has produced no evidence at all until it is nearly done.

    Waves 15-17 reached 112 of 224 cells with every attention arm at 12/12 and
    every rate control at zero -- half a campaign for one usable contrast, and a
    spot reclaim at that moment would have thrown it away. Longest-first
    minimises makespan and maximises the damage from losing the fleet early.
    """

    def plan(self, waves, priority):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/aws/plan_cells.py"),
             "--waves", waves, "--priority", priority, "--out", "-"],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_no_treatment_precedes_a_control_of_the_same_priority(self):
        cells = self.plan("w20", "w20")
        seen_treatment = False
        for c in cells:
            if c["attn_dim"] is not None:
                seen_treatment = True
            elif seen_treatment:
                self.fail(f"control {c['id']} is scheduled after a treatment; "
                          f"every treatment before it is unpairable")

    def test_treatments_are_still_longest_first_within_a_priority_group(self):
        """Controls-first must not cost the makespan ordering it sits on top of.

        Within a group, not globally: `--priority` deliberately promotes a whole
        wave ahead of cheaper cells elsewhere, so a global check would assert
        that the priority flag does not work.
        """
        sys.path.insert(0, str(ROOT / "scripts" / "aws"))
        import plan_cells
        for waves, priority in (("w18,w19", "w19"), ("w20", "w20")):
            groups = {}
            for c in self.plan(waves, priority):
                if c["attn_dim"] is None:
                    continue
                key = c["wave"].startswith(tuple(priority.split(",")))
                groups.setdefault(key, []).append(plan_cells.estimated_seconds(c))
            for key, costs in groups.items():
                self.assertEqual(
                    costs, sorted(costs, reverse=True),
                    f"treatments in the {'priority' if key else 'ordinary'} group "
                    f"of {waves} are no longer longest-first")

    def test_the_cheap_half_really_is_cheap(self):
        """The rule is only free because controls cost a small share. If that
        stops being true the trade-off needs revisiting rather than assuming."""
        sys.path.insert(0, str(ROOT / "scripts" / "aws"))
        import plan_cells
        cells = self.plan("w20", "w20")
        control = sum(plan_cells.estimated_seconds(c)
                      for c in cells if c["attn_dim"] is None)
        total = sum(plan_cells.estimated_seconds(c) for c in cells)
        self.assertLess(control / total, 0.25,
                        f"controls are {100 * control / total:.0f}% of the work; "
                        f"front-loading them is no longer close to free")



class BothQueueReadersAgree(unittest.TestCase):
    """`claim_next.py` re-reads the published queue; `run_cell.py` did not.

    So a wave appended mid-campaign was claimed by one and rejected by the
    other. On 2026-08-27 all eighty cells of wave 20 were claimed and failed
    instantly with "is not in the plan", consuming their claims -- dead rather
    than retried. Fixing claim_next alone was half a fix.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.boot = self.root / "cells.json"
        self.boot.write_text(json.dumps([{"id": "old__cell__s1", "hidden": 128}]))
        self.stub = self.root / "bin"
        self.stub.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def fake_aws(self, published: str | None):
        """A stub `aws` that serves the published queue, or fails."""
        script = self.stub / "aws"
        if published is None:
            script.write_text("#!/usr/bin/env bash\nexit 1\n")
        else:
            script.write_text("#!/usr/bin/env bash\ncat <<'EOF'\n"
                              + published + "\nEOF\n")
        script.chmod(0o755)

    def run_cell(self, cell_id: str):
        env = dict(os.environ, PATH=f"{self.stub}:{os.environ['PATH']}")
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/aws/run_cell.py"), cell_id,
             "--plan", str(self.boot), "--bucket", "some-bucket",
             "--work", str(self.root / "w"),
             "--binary", str(self.root / "no-such-binary")],
            capture_output=True, text=True, env=env)

    def test_a_cell_absent_from_the_boot_copy_is_taken_from_the_published_queue(self):
        self.fake_aws(json.dumps([{"id": "new__cell__s1", "n_inputs": 140,
                                   "hidden": 128, "seed": 1, "epochs": 1,
                                   "contract": "published-2ms",
                                   "geometry": "adjacent-sum-5", "attn_dim": None,
                                   "attn_layers": None, "temporal": "intact",
                                   "temporal_seed": None, "surrogate_scale": None,
                                   "clip_grad_norm": None, "n_train": 8156}]))
        proc = self.run_cell("new__cell__s1")
        self.assertNotIn("is not in the plan", proc.stderr,
                         "an appended wave is still rejected by the boot copy")
        self.assertIn("present in the published queue", proc.stderr)

    def test_a_cell_in_neither_is_still_refused(self):
        """The guard must not become 'accept anything'."""
        self.fake_aws(json.dumps([{"id": "other__cell__s1"}]))
        self.assertIn("is not in the plan", self.run_cell("ghost__cell__s1").stderr)

    def test_an_unreachable_queue_falls_back_and_says_so(self):
        self.fake_aws(None)
        proc = self.run_cell("new__cell__s1")
        self.assertIn("is not in the plan", proc.stderr)

    def test_bootstrap_passes_the_bucket_through(self):
        """The fix is inert unless the worker actually supplies --bucket."""
        text = (ROOT / "scripts/aws/bootstrap.sh").read_text()
        self.assertIn('--bucket "$BUCKET"', text,
                      "run_cell.py cannot re-read the queue without the bucket; "
                      "the fix would be present and dead")



class ThePaperIsSweptTest(unittest.TestCase):
    """`check_every_number.py` sweeps the manuscript as well as the waves.

    Until 2026-08-27 it did not, and the class that stood here asserted the
    announcement of that limit -- correctly, because a limit nobody is told
    about is indistinguishable from no limit. The limit is now closed rather
    than announced, so the assertion is retired rather than weakened: the sweep
    is exercised in `scripts/test_paper_number_sweep.py`, and what remains here
    is the one thing that file cannot check, namely that the announcement did
    not survive the thing it was announcing.
    """

    def test_the_announcement_is_gone_from_the_source(self):
        source = (ROOT / "scripts/check_every_number.py").read_text()
        self.assertNotIn("PAPER_UNSWEPT", source,
                         "the manuscript is swept; a constant naming it as "
                         "unswept would be a disclosure of a limit that has "
                         "been closed")

    def test_the_sweep_has_its_own_tests(self):
        self.assertTrue((ROOT / "scripts/test_paper_number_sweep.py").is_file())


class ThreadCountProvenanceTest(AwsScriptedTest):
    """The launcher must say when it would split the fleet's thread count.

    `--threads-per-cell` defaults to 4; the fleet running on 2026-08-27 was
    launched at 16. Scaling with the default produced a fleet running both, and
    the only witness was a hostlog line. The notice exists so the next operator
    makes that trade on purpose.

    Both directions are pinned. A notice that cannot stay silent is noise the
    reader learns to skip, which is the same defect as one that cannot fire.
    """

    def run_notice(self, gates, requested):
        """Drive `report_thread_mismatch` against a scripted fleet.

        `gates` maps instance id -> the gate JSON body, or None for an instance
        whose gate object cannot be read at all.
        """
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "launch_mod", ROOT / "scripts/aws/launch.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def handler(argv):
            if "describe-instances" in argv:
                return 0, json.dumps(list(gates)), ""
            if "cp" in argv:
                key = [a for a in argv if a.startswith("s3://")][0]
                iid = key.rsplit("/", 1)[1][: -len(".json")]
                body = gates.get(iid)
                if body is None:
                    return 1, "", "NoSuchKey"
                return 0, json.dumps(body), ""
            raise AssertionError(f"unscripted call: {argv}")

        self.fake = FakeAws(handler)
        buf = io.StringIO()
        original, mod.subprocess.run = mod.subprocess.run, self.fake
        try:
            with contextlib.redirect_stdout(buf):
                mod.report_thread_mismatch("bkt", "us-east-1", requested)
        finally:
            mod.subprocess.run = original
        return buf.getvalue()

    def test_a_matching_fleet_says_nothing(self):
        out = self.run_notice({"i-1": {"threads_per_cell": 16},
                               "i-2": {"threads_per_cell": 16}}, 16)
        self.assertEqual(out, "", f"notice fired on a fleet that matches: {out!r}")

    def test_an_empty_fleet_says_nothing(self):
        """The first launch of a campaign has nothing to disagree with."""
        self.assertEqual(self.run_notice({}, 4), "")

    def test_a_split_fleet_is_named_with_both_counts(self):
        out = self.run_notice({"i-1": {"threads_per_cell": 16}}, 4)
        self.assertIn("16 threads", out)
        self.assertIn("requests 4", out)

    def test_an_unreadable_gate_is_reported_as_unrecorded_not_as_agreement(self):
        """"Could not be read" and "matches" must never look the same.

        Every instance launched before the gate JSON carried the field lands
        here, which is the fleet this notice was written for.
        """
        out = self.run_notice({"i-1": None}, 4)
        self.assertIn("unrecorded", out)

    def test_the_bootstrap_records_the_field_the_notice_reads(self):
        """The notice is only as good as the provenance it reads."""
        boot = (ROOT / "scripts/aws/bootstrap.sh").read_text()
        self.assertIn('"threads_per_cell":', boot)
        self.assertIn('"$THREADS_PER_CELL"', boot)


class ReleaseSkipsFailedCellsTest(AwsScriptedTest):
    """A cell with a failure log ran. It must not be released as an orphan.

    `release_dead_claims` computed `held - done - live`, where `done` was only
    `results/`. A cell whose training went non-finite is claimed, has no result
    and is not running -- identical, under that expression, to a cell no worker
    ever touched. A dry run on 2026-08-27 called 22 of them orphaned, 17 of
    them from waves 11-14.

    Re-queuing one cannot produce a different answer: the seed and the binary
    are both pinned, so it burns a slot and lands back in `failures/`. The
    campaign has exactly one legitimate reason to re-run a claimed cell -- the
    worker died mid-run -- and this pins that the two cases stay apart.
    """

    ORPHAN = "w20rec__rec-alif-attn__h128__s5170014"
    FAILED = "w20rec__rec-alif__h128__s5170013"
    LIVE = "w20rec__ff-fixed__h128__s5170031"
    DONE = "w20rec__ff-fixed__h128__s5170030"

    def release(self, apply=False):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "rdc_mod", ROOT / "scripts/aws/release_dead_claims.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.time = types.SimpleNamespace(sleep=lambda _: None)

        def handler(argv):
            if "list-objects-v2" in argv:
                prefix = argv[argv.index("--prefix") + 1]
                names = {
                    "results/": [self.DONE + ".json"],
                    "claims/": [self.ORPHAN, self.FAILED, self.LIVE, self.DONE],
                    "failures/": [self.FAILED + ".log"],
                }[prefix]
                return 0, json.dumps(
                    {"Contents": [{"Key": prefix + n} for n in names]}), ""
            if "describe-instances" in argv:
                return 0, "i-live\n", ""
            if "send-command" in argv:
                return 0, "cmd-1\n", ""
            if "get-command-invocation" in argv:
                return 0, f"/tmp/{self.LIVE}/cell.json\n", ""
            if "rm" in argv:
                return 0, "", ""
            raise AssertionError(f"unscripted call: {argv}")

        argv = ["release_dead_claims.py", "--bucket", "bkt"]
        if apply:
            argv.append("--apply")
        self.drive(mod, handler, argv, mod.main)

    def test_a_failed_cell_is_not_counted_as_an_orphan(self):
        self.release()
        self.assertIn("orphaned: 1", self.stdout, self.stdout)
        self.assertIn(self.ORPHAN, self.stdout)
        self.assertNotIn(self.FAILED, self.stdout)

    def test_the_failure_count_is_reported_not_silently_subtracted(self):
        """A cell dropped without being named is a cell nobody knows about."""
        self.release()
        self.assertIn("failed: 1", self.stdout, self.stdout)

    def test_only_the_orphan_is_actually_deleted(self):
        self.release(apply=True)
        removed = [c for c in self.fake.calls if "rm" in c]
        self.assertEqual(len(removed), 1, removed)
        self.assertIn(f"s3://bkt/claims/{self.ORPHAN}", removed[0])

    def test_a_running_cell_is_never_released(self):
        self.release(apply=True)
        removed = " ".join(" ".join(c) for c in self.fake.calls if "rm" in c)
        self.assertNotIn(self.LIVE, removed)


class PinnedBinaryLaunchGateTest(unittest.TestCase):
    """The wrong-bucket launch, which no existing check could catch.

    `launch.py --bucket` defaults to `binn-campaign-{account}-{region}`. That is
    the v1 bucket, pinned to `22d97c51...`; the v2 bucket is pinned to
    `3afd4434...`. Wave 24 reuses wave 22's e400 intact and bin-shuffled arms
    and is therefore only valid on the v2 binary.

    `bootstrap.sh:83` aborts on a pin mismatch, and that check CANNOT fire on
    this failure: a launch into the wrong bucket is not a mismatch. Every worker
    agrees with that bucket's own pin, boots clean, and writes cells that carry
    no `binary_sha256` at all -- only the per-instance gate object does. A
    corpus silently built from two binaries would look exactly like one built
    from one, which is the defect wave 22 spent 324 extra cells avoiding.
    """

    PIN_V2 = "3afd4434431a75a26cc9d5fa46831341fc2f1dd0ef08dc308e18ca139b576364"
    PIN_V1 = "22d97c51ab0204702ce44661683ff8c759c29d7f3379e2f6606b048f4f032104"

    def scripted(self, stdout="", returncode=0, raises=None):
        import launch

        def fake_run(argv, **kwargs):
            if raises is not None:
                raise raises
            class R:
                pass
            r = R()
            r.returncode, r.stdout, r.stderr = returncode, stdout, "no such key"
            return r

        original, launch.subprocess.run = launch.subprocess.run, fake_run
        self.addCleanup(lambda: setattr(launch.subprocess, "run", original))
        return launch

    def test_the_default_bucket_is_refused_for_a_wave_that_reuses_arms(self):
        """The exact operator slip: `--bucket` omitted, so v1's binary answers."""
        launch = self.scripted(stdout=self.PIN_V1 + "\n")
        with self.assertRaises(SystemExit) as caught:
            launch.require_pinned_binary(
                "binn-campaign-511192439661-us-east-1", "us-east-1", self.PIN_V2)
        message = str(caught.exception)
        self.assertIn("REFUSING TO LAUNCH", message)
        self.assertIn(self.PIN_V1, message, "the message must name what it found")
        self.assertIn(self.PIN_V2, message, "and what was required")

    def test_a_matching_pin_launches(self):
        launch = self.scripted(stdout=self.PIN_V2 + "\n")
        launch.require_pinned_binary("bkt", "us-east-1", self.PIN_V2)

    def test_a_bucket_with_no_pin_is_refused_rather_than_pinned_afresh(self):
        """No pin means `bootstrap.sh` BUILDS one. That is a new experiment, not
        an inherited one, and it is the quietest way to get a second binary."""
        launch = self.scripted(returncode=1)
        with self.assertRaises(SystemExit) as caught:
            launch.require_pinned_binary("empty-bkt", "us-east-1", self.PIN_V2)
        self.assertIn("REFUSING TO LAUNCH", str(caught.exception))

    def test_an_empty_pin_object_is_refused(self):
        """A zero-byte `binary.sha256` reads as success with an empty body. It
        must not compare equal to anything, and it must not print as a match."""
        launch = self.scripted(stdout="   \n")
        with self.assertRaises(SystemExit) as caught:
            launch.require_pinned_binary("bkt", "us-east-1", self.PIN_V2)
        self.assertIn("REFUSING TO LAUNCH", str(caught.exception))

    def test_a_wedged_read_is_not_treated_as_a_pass(self):
        """A check that could not run must never report what a check that ran
        and passed reports."""
        launch = self.scripted(
            raises=subprocess.TimeoutExpired(cmd="aws", timeout=300))
        with self.assertRaises(SystemExit) as caught:
            launch.require_pinned_binary("bkt", "us-east-1", self.PIN_V2)
        self.assertIn("did not answer", str(caught.exception))


class ProvenanceGateTest(unittest.TestCase):
    """`collect.py` printed its binary warnings and returned 0 regardless.

    `PREREG_2026-09-01_ORDER_SYNCHRONY_AND_BUDGET.md` §5 rests on "every cell in
    this bucket came from one named binary", and a warning nobody is required to
    read is not a basis for a published contrast. `--require-binary-sha256`
    turns the warning into an exit code.
    """

    A = "a" * 64
    B = "b" * 64

    def test_the_required_binary_alone_is_clean(self):
        import collect
        self.assertEqual(collect.provenance_failures({self.A}, [], self.A), [])

    def test_a_different_binary_fails(self):
        import collect
        failures = collect.provenance_failures({self.B}, [], self.A)
        self.assertEqual(len(failures), 1)
        self.assertIn("required", failures[0])

    def test_no_gate_naming_any_binary_fails_rather_than_passing_quietly(self):
        """The quiet one. An empty set means nothing DISAGREED, which is not the
        same as everything agreeing, and it is what an unlisted or wrong prefix
        produces."""
        import collect
        failures = collect.provenance_failures(set(), [], self.A)
        self.assertEqual(len(failures), 1)
        self.assertIn("unconfirmed", failures[0])

    def test_an_unattributed_report_fails_even_beside_the_right_binary(self):
        """One instance whose gate names no binary is one instance whose cells
        are unattributable -- and its cells are in the same corpus."""
        import collect
        failures = collect.provenance_failures({self.A}, ["i-old.json"], self.A)
        self.assertEqual(len(failures), 1)
        self.assertIn("i-old.json", failures[0])

    def test_both_failures_are_reported_not_just_the_first(self):
        import collect
        failures = collect.provenance_failures({self.B}, ["i-old.json"], self.A)
        self.assertEqual(len(failures), 2, failures)


class OperatorInvariantsMirrorTheBinary(unittest.TestCase):
    """`cell_validity.temporal_invariants` duplicates a Rust table.

    Same reason as the batch size above, and higher stakes: this table is what
    decides whether a manipulated cell is valid. If the Python copy drifted from
    `TemporalCondition::invariants`, a cell the binary refused to produce could
    be accepted by the artefact gate, or -- worse in this campaign's direction
    -- a legitimate cell could be voided after the machine-hours were spent.

    The three constants are parsed out of the Rust source rather than compared
    through a fixture, so renaming or retuning one on either side fails here
    instead of silently in a wave.
    """

    @staticmethod
    def _rust_source():
        return (ROOT / "binn-learn/src/shd_temporal.rs").read_text()

    def test_the_shared_constants_agree(self):
        import cell_validity
        src = self._rust_source()
        pairs = [
            (r"pub const FULL_SHUFFLE_DISPLACEMENT_FLOOR: f64 = 1\.0 / (\d+)\.0;",
             lambda m: 1.0 / float(m.group(1)),
             cell_validity.FULL_SHUFFLE_DISPLACEMENT_FLOOR),
            (r"pub const DROPOUT_BAND_SIGMAS: f64 = ([\d.]+);",
             lambda m: float(m.group(1)),
             cell_validity.DROPOUT_BAND_SIGMAS),
            (r"\(1\.0 - 1\.0 / window as f64 - ([\d.]+)\)\.max\(0\.0\)",
             lambda m: float(m.group(1)),
             cell_validity.WINDOW_RELOCATED_SLACK),
        ]
        for pattern, extract, python_value in pairs:
            match = re.search(pattern, src)
            self.assertIsNotNone(
                match, f"the Rust binding for {pattern!r} moved or was renamed; "
                       "the mirrored constant can no longer be checked")
            self.assertAlmostEqual(extract(match), python_value, places=12)

    def test_the_relocated_floor_of_the_full_shuffles_is_the_rust_one(self):
        import cell_validity
        src = self._rust_source()
        match = re.search(r"relocated: \(0\.5, 1\.0\),", src)
        self.assertIsNotNone(match, "the full-shuffle relocated band moved")
        for condition in ("bin-shuffled", "channel-shuffled", "reversed"):
            self.assertEqual(
                cell_validity.temporal_invariants(condition)["relocated"],
                (cell_validity.RELOCATED_MIN, 1.0), condition)

    def test_every_operator_the_rust_parser_accepts_has_python_invariants(self):
        """A label reachable from `--temporal` must be gated on both sides."""
        import cell_validity
        labels = ["intact", "bin-shuffled", "channel-shuffled", "reversed",
                  "hidden-shuffled",
                  "window-shuffled-w2", "window-shuffled-w8", "window-shuffled-w64",
                  "spike-dropout-p1", "spike-dropout-p10", "spike-dropout-p99"]
        for label in labels:
            self.assertIsNotNone(
                cell_validity.temporal_invariants(label),
                f"{label} parses in Rust but has no Python invariants")

    def test_degenerate_labels_have_no_invariants_on_either_side(self):
        import cell_validity
        for label in ("window-shuffled-w1", "window-shuffled-w0",
                      "spike-dropout-p0", "spike-dropout-p100",
                      "window-shuffled-wide", "shuffled"):
            self.assertIsNone(cell_validity.temporal_invariants(label), label)

    def test_a_dropout_cell_is_not_voided_for_changing_counts(self):
        """The gate this table replaced would have voided every dropout cell."""
        import cell_validity
        cell = {
            "temporal_condition": "spike-dropout-p30",
            "temporal_audit": {
                "samples": 8156, "counts_preserved": False, "count_mismatches": 8156,
                "relocated_fraction": 0.0, "mean_bin_displacement": 0.0,
                "max_bin_displacement": 0.0, "mean_steps": 358.0,
                "occupied_bins_before": 300.0, "occupied_bins_after": 295.0,
                "count_before": 4_000_000.0, "count_after": 2_800_000.0,
            },
        }
        self.assertEqual(cell_validity._temporal_problems(cell, None), [])

    def test_a_dropout_cell_at_the_wrong_rate_is_voided(self):
        import cell_validity
        cell = {
            "temporal_condition": "spike-dropout-p30",
            "temporal_audit": {
                "samples": 8156, "counts_preserved": False, "count_mismatches": 8156,
                "relocated_fraction": 0.0, "mean_bin_displacement": 0.0,
                "max_bin_displacement": 0.0, "mean_steps": 358.0,
                "occupied_bins_before": 300.0, "occupied_bins_after": 295.0,
                # (1 - 0.3)^2: the mask applied twice.
                "count_before": 4_000_000.0, "count_after": 1_960_000.0,
            },
        }
        problems = cell_validity._temporal_problems(cell, None)
        self.assertTrue(any("retained" in p for p in problems), problems)

    def test_a_window_cell_that_moved_too_far_is_voided(self):
        import cell_validity
        cell = {
            "temporal_condition": "window-shuffled-w8",
            "temporal_audit": {
                "samples": 8156, "counts_preserved": True, "count_mismatches": 0,
                "relocated_fraction": 0.87, "mean_bin_displacement": 2.6,
                "max_bin_displacement": 41.0, "mean_steps": 358.0,
                "occupied_bins_before": 300.0, "occupied_bins_after": 300.0,
                "count_before": 4_000_000.0, "count_after": 4_000_000.0,
            },
        }
        problems = cell_validity._temporal_problems(cell, None)
        self.assertTrue(any("max_bin_displacement" in p for p in problems), problems)

    def test_a_full_shuffle_that_barely_moved_is_voided(self):
        """The gap the displacement floor closes: a narrow shuffle mislabelled."""
        import cell_validity
        cell = {
            "temporal_condition": "bin-shuffled",
            "temporal_audit": {
                "samples": 8156, "counts_preserved": True, "count_mismatches": 0,
                # A w4 window shuffle's numbers, wearing the full shuffle's label.
                "relocated_fraction": 0.75, "mean_bin_displacement": 1.25,
                "max_bin_displacement": 3.0, "mean_steps": 358.0,
                "occupied_bins_before": 300.0, "occupied_bins_after": 300.0,
                "count_before": 4_000_000.0, "count_after": 4_000_000.0,
            },
        }
        problems = cell_validity._temporal_problems(cell, None)
        self.assertTrue(any("floor" in p for p in problems), problems)

    def test_an_unrecognised_operator_is_a_problem_not_a_pass(self):
        import cell_validity
        cell = {"temporal_condition": "jitter-p5", "temporal_audit": {"samples": 1}}
        problems = cell_validity._temporal_problems(cell, None)
        self.assertTrue(any("no registered invariants" in p for p in problems), problems)

    def test_cells_predating_the_operator_fields_are_counted_not_waved_through(self):
        import cell_validity
        old = {"temporal_condition": "bin-shuffled",
               "temporal_audit": {"samples": 1, "counts_preserved": True,
                                  "relocated_fraction": 0.99,
                                  "mean_bin_displacement": 120.0}}
        new = {"temporal_condition": "bin-shuffled",
               "temporal_audit": {"samples": 1, "counts_preserved": True,
                                  "relocated_fraction": 0.99,
                                  "mean_bin_displacement": 120.0,
                                  "max_bin_displacement": 350.0, "mean_steps": 358.0,
                                  "count_before": 10.0, "count_after": 10.0,
                                  "hidden_permutation_relocated": 0.0}}
        intact = {"temporal_condition": "intact"}
        self.assertEqual(cell_validity.temporal_fields_absent([old, new, intact]), 1)
        # And the old cell still passes on the clauses that can run.
        self.assertEqual(cell_validity._temporal_problems(old, None), [])

    def test_the_rust_parser_and_the_python_table_accept_the_same_names(self):
        """Neither side may reach an operator the other cannot gate.

        Parsed out of the Rust match arms rather than listed here, so adding a
        `--temporal` label without a Python entry fails at this line instead of
        at the first cell that used it.
        """
        import cell_validity
        src = self._rust_source()
        block = src[src.index("pub fn parse(value: &str)"):src.index("pub fn window_shuffled")]
        exact = set(re.findall(r'"([a-z-]+)" => return Ok', block))
        self.assertEqual(
            exact,
            {"intact", "bin-shuffled", "channel-shuffled", "reversed", "hidden-shuffled"},
            "the Rust parser's fixed labels changed")
        prefixes = set(re.findall(r'strip_prefix\("([a-z-]+)"\)', block))
        self.assertEqual(prefixes, {"window-shuffled-w", "spike-dropout-p"},
                         "the Rust parser's parameterised labels changed")
        for label in exact:
            self.assertIsNotNone(cell_validity.temporal_invariants(label), label)
        for prefix in prefixes:
            self.assertIsNotNone(
                cell_validity.temporal_invariants(f"{prefix}8"), prefix)

    def test_a_hidden_shuffled_cell_without_its_one_field_is_not_waved_through(self):
        """It is invisible in every other field, so absence is a problem."""
        import cell_validity
        cell = {
            "temporal_condition": "hidden-shuffled",
            "temporal_audit": {
                "samples": 8156, "counts_preserved": True, "count_mismatches": 0,
                "relocated_fraction": 0.0, "mean_bin_displacement": 0.0,
                "max_bin_displacement": 0.0, "mean_steps": 358.0,
                "occupied_bins_before": 300.0, "occupied_bins_after": 300.0,
                "count_before": 4_000_000.0, "count_after": 4_000_000.0,
            },
        }
        problems = cell_validity._temporal_problems(cell, None)
        self.assertTrue(
            any("hidden_permutation_relocated" in p for p in problems), problems)

    def test_a_hidden_shuffled_cell_that_never_permuted_is_voided(self):
        import cell_validity
        cell = {
            "temporal_condition": "hidden-shuffled",
            "temporal_audit": {
                "samples": 8156, "counts_preserved": True, "count_mismatches": 0,
                "relocated_fraction": 0.0, "mean_bin_displacement": 0.0,
                "max_bin_displacement": 0.0, "mean_steps": 358.0,
                "occupied_bins_before": 300.0, "occupied_bins_after": 300.0,
                "count_before": 4_000_000.0, "count_after": 4_000_000.0,
                "hidden_permutation_relocated": 0.0,
            },
        }
        problems = cell_validity._temporal_problems(cell, None)
        self.assertTrue(any("outside" in p for p in problems), problems)


class PlanAgreementIsChecked(unittest.TestCase):
    """A cell must have run what the plan asked for, on every pinned field.

    `temporal_condition` was already compared against the plan. Nothing else
    was, and `attn_readout` is the field where that matters most: it comes from
    the weight file, and `train-cell` has no flag to cross-check it against --
    unlike `--arm`, which it accepts and does compare. A plan asking for a
    `qk-norm` cell while pointing at a default weight file produces a perfectly
    healthy `default` cell, and PREREG_2026-09-03 registers those two as
    different instruments whose results do not transfer.
    """

    @staticmethod
    def _cell(**overrides):
        cell = {
            "mechanical_status": "COMPLETE", "non_finite_events": 0,
            "classes_predicted": 20, "majority_prediction": 0.1,
            "silent_fraction": 0.1, "saturated_fraction": 0.0,
            "accuracy": 0.83, "temporal_condition": "intact",
            "arm": "ff+fixed+attn", "attn_readout": "default",
            "attn_dim": 32, "attn_layers": 4, "tau_m": 10.050000191,
        }
        cell.update(overrides)
        return cell

    def test_a_matching_plan_is_clean(self):
        import cell_validity
        spec = {"arm": "ff+fixed+attn", "attn_readout": "default",
                "attn_dim": 32, "attn_layers": 4, "tau_m": 10.05,
                "temporal": "intact"}
        self.assertEqual(cell_validity.validity_problems(self._cell(), spec), [])

    def test_the_wrong_read_out_is_caught(self):
        import cell_validity
        problems = cell_validity.validity_problems(
            self._cell(), {"attn_readout": "qk-norm"})
        self.assertTrue(any("attn_readout" in p for p in problems), problems)

    def test_the_wrong_membrane_is_caught(self):
        import cell_validity
        problems = cell_validity.validity_problems(
            self._cell(), {"tau_m": 20.0})
        self.assertTrue(any("tau_m" in p for p in problems), problems)

    def test_a_float_plan_matches_the_f32_the_cell_records(self):
        """A plan writes 10.05; the cell records what that rounds to in f32."""
        import cell_validity
        self.assertEqual(
            cell_validity._plan_agreement_problems(self._cell(), {"tau_m": 10.05}), [])

    def test_a_field_the_plan_does_not_pin_is_not_asserted_about(self):
        import cell_validity
        self.assertEqual(
            cell_validity._plan_agreement_problems(self._cell(), {"arm": "ff+fixed+attn"}), [])

    def test_a_pinned_field_the_cell_lacks_is_a_problem_not_a_pass(self):
        import cell_validity
        cell = self._cell()
        del cell["attn_readout"]
        problems = cell_validity._plan_agreement_problems(cell, {"attn_readout": "qk-norm"})
        self.assertTrue(any("records no attn_readout" in p for p in problems), problems)

    def test_every_archived_cell_still_passes_without_a_plan(self):
        """No spec, no assertions -- the two call sites that have none are safe."""
        import cell_validity
        self.assertEqual(cell_validity._plan_agreement_problems(self._cell(), None), [])

    def test_a_null_in_the_plan_is_not_a_pin(self):
        """The campaign's plans write null for fields that do not apply.

        Read as a pin, `attn_dim: null` on a rate arm voided 886 archived cells
        on this check's first run against the corpus: their plans say null and
        the cells, correctly, carry no attn_dim at all. The whole corpus is
        clean under the repaired rule -- 2,297 cells matched to a plan entry,
        zero disagreements.
        """
        import cell_validity
        rate_cell = {"arm": "ff+fixed", "accuracy": 0.73}
        rate_spec = {"arm": "ff+fixed", "attn_dim": None, "attn_layers": None,
                     "surrogate_scale": None, "clip_grad_norm": None}
        self.assertEqual(
            cell_validity._plan_agreement_problems(rate_cell, rate_spec), [])

    def test_every_archived_cell_agrees_with_its_own_plan_entry(self):
        """The check must not void anything a published verdict rests on."""
        import cell_validity
        root = ROOT / "results" / "shd_attention_campaign_v2"
        specs = {}
        for plan in sorted(root.glob("plan*.json")):
            payload = json.loads(plan.read_text())
            entries = payload.get("cells", payload) if isinstance(payload, dict) else payload
            for entry in entries:
                if isinstance(entry, dict) and "id" in entry:
                    specs[entry["id"]] = entry
        matched = 0
        for path in sorted(root.rglob("*.json")):
            if path.name.startswith("plan") or path.name == "manifest.json":
                continue
            try:
                cell = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            if "accuracy" not in cell:
                continue
            spec = specs.get(path.stem)
            if spec is None:
                continue
            matched += 1
            self.assertEqual(
                cell_validity._plan_agreement_problems(cell, spec), [],
                f"{path.name} disagrees with its plan entry")
        self.assertGreater(matched, 2000, f"only {matched} cells matched a plan")


class RunCellBuildsTheFlagsAWaveAsksFor(unittest.TestCase):
    """The command line is a pure function of the plan entry, so it is testable.

    Before this, the only witness that a wave ran the flags its plan asked for
    was a log on a terminated spot instance. Every new instrument added in
    2026-09-03 -- the read-out variants, the membrane constant, the probe, the
    speaker split -- is reachable only through this file, and a plan key that
    silently did nothing would produce a healthy cell of the wrong arm.
    """

    @staticmethod
    def _spec(**overrides):
        spec = {
            "id": "wXX__ff-fixed-attn__h128__s5170001",
            "n_inputs": 140, "hidden": 128, "seed": 5170001, "epochs": 400,
            "n_train": 8156, "arm": "ff+fixed+attn",
            "contract": "published-2ms", "geometry": "adjacent-sum-5",
            "attn_dim": 32, "attn_layers": 4, "temporal": "intact",
            "temporal_seed": None, "surrogate_scale": None, "clip_grad_norm": None,
        }
        spec.update(overrides)
        return spec

    def _init(self, **overrides):
        import importlib.util
        spec_file = ROOT / "scripts/aws/run_cell.py"
        module_spec = importlib.util.spec_from_file_location("run_cell", spec_file)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module

    def test_a_plan_without_the_new_keys_is_unchanged(self):
        """The clause that keeps every archived wave reproducible."""
        run_cell = self._init()
        init = run_cell.init_command("BIN", self._spec(), Path("w"), Path("o"))
        train = run_cell.train_command("BIN", self._spec(), Path("w"), Path("o"),
                                       Path("k"), "ev", "id")
        for absent in ("--attn-readout", "--tau-m", "--probe-epochs",
                       "--probe-out", "--train-speakers", "--val-speakers"):
            self.assertNotIn(absent, init + train, absent)

    def test_the_default_read_out_is_omitted_not_passed(self):
        """Passing it would write SHDWGT4 and break the reproduction gate."""
        run_cell = self._init()
        init = run_cell.init_command("BIN", self._spec(attn_readout="default"),
                                     Path("w"), Path("o"))
        self.assertNotIn("--attn-readout", init)

    def test_a_named_read_out_reaches_init(self):
        run_cell = self._init()
        init = run_cell.init_command("BIN", self._spec(attn_readout="qk-norm"),
                                     Path("w"), Path("o"))
        self.assertIn("--attn-readout", init)
        self.assertEqual(init[init.index("--attn-readout") + 1], "qk-norm")

    def test_the_membrane_constant_reaches_train_cell(self):
        run_cell = self._init()
        train = run_cell.train_command("BIN", self._spec(tau_m=20.0), Path("w"),
                                       Path("o"), Path("k"), "ev", "id")
        self.assertEqual(train[train.index("--tau-m") + 1], "20.0")

    def test_probe_epochs_are_joined_and_paired_with_an_output(self):
        run_cell = self._init()
        train = run_cell.train_command(
            "BIN", self._spec(probe_epochs=[1, 25, 400], probe_max_samples=128),
            Path("w"), Path("o"), Path("/tmp/k"), "ev", "id")
        self.assertEqual(train[train.index("--probe-epochs") + 1], "1,25,400")
        self.assertIn("--probe-out", train)
        self.assertTrue(train[train.index("--probe-out") + 1].endswith("probe.jsonl"))
        self.assertEqual(train[train.index("--probe-max-samples") + 1], "128")

    def test_a_probe_request_is_never_half_assembled(self):
        """The binary refuses half a request; this must not build one."""
        run_cell = self._init()
        train = run_cell.train_command("BIN", self._spec(probe_epochs=[1]),
                                       Path("w"), Path("o"), Path("k"), "ev", "id")
        self.assertEqual("--probe-epochs" in train, "--probe-out" in train)

    def test_a_speaker_split_without_its_sidecar_refuses(self):
        """Running it unsplit would look exactly like a wave that never asked."""
        run_cell = self._init()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as caught:
                run_cell.train_command("BIN", self._spec(val_speakers=[6, 7]),
                                       Path("w"), Path("o"), Path("k"), tmp, "cell-id")
            self.assertIn("refusing to run it as an unsplit cell", str(caught.exception))

    def test_a_speaker_split_with_its_sidecar_is_passed_through(self):
        run_cell = self._init()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "train.speakers").write_bytes(b"SHDSPK1\x00\x00\x00\x00\x00")
            train = run_cell.train_command("BIN", self._spec(val_speakers=[6, 7]),
                                           Path("w"), Path("o"), Path("k"), tmp, "id")
            self.assertEqual(train[train.index("--val-speakers") + 1], "6,7")
            self.assertTrue(
                train[train.index("--train-speakers") + 1].endswith("train.speakers"))


class NumericsPlanAndLauncherTest(unittest.TestCase):
    """`numerics` in a plan entry reaches `train-cell`, and only when it is blas.

    The dangerous direction is the quiet one: an exact wave whose command line
    gained a token would no longer be the command its archived cells were run
    with. So every entry of an archived plan is pinned to produce the same
    command with the key absent and with `"numerics": "exact"`, and the same
    entries are pinned to regenerate byte-identically from `plan_cells`.
    """

    PLAN = ROOT / "results" / "shd_attention_wave29_local" / "plan_w29.json"

    @staticmethod
    def _run_cell():
        import importlib.util
        module_spec = importlib.util.spec_from_file_location(
            "run_cell_numerics", ROOT / "scripts/aws/run_cell.py")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module

    def _train(self, spec):
        return self._run_cell().train_command(
            "BIN", spec, Path("w"), Path("o"), Path("k"), "ev", spec["id"])

    def _archived(self):
        entries = json.loads(self.PLAN.read_text())
        self.assertEqual(len(entries), 48, "the archived plan is not the one this pins")
        return entries

    def test_archived_plan_commands_are_unchanged_by_the_key(self):
        run_cell = self._run_cell()
        flagged = 0
        for entry in self._archived():
            absent = self._train(entry)
            explicit = self._train({**entry, "numerics": "exact"})
            flagged += "--numerics" in absent + explicit
            if absent != explicit:
                self.fail(f"{entry['id']}: exact adds tokens: {explicit}")
            if run_cell.init_command("BIN", entry, Path("w"), Path("o")) != \
                    run_cell.init_command("BIN", {**entry, "numerics": "exact"},
                                          Path("w"), Path("o")):
                self.fail(f"{entry['id']}: init changed by numerics=exact")
        self.assertEqual(flagged, 0, "an exact command line gained --numerics")

    def test_an_archived_command_line_is_pinned_literally(self):
        entry = self._archived()[0]
        self.assertEqual(self._train(entry), [
            "BIN", "train-cell",
            "--train-events", "ev/train.events", "--test-events", "ev/test.events",
            "--contract", "published-2ms", "--geometry", "adjacent-sum-5",
            "--weights", "w", "--orders", "o", "--epochs", "400", "--arm", "ff+fixed",
            "--out", "k/cell.json", "--seed", "5290001"])

    def test_blas_adds_exactly_the_flag_and_nothing_else(self):
        for entry in self._archived():
            base = self._train(entry)
            blas = self._train({**entry, "numerics": "blas"})
            self.assertEqual(blas[: len(base)], base, entry["id"])
            self.assertEqual(blas[len(base):], ["--numerics", "blas"], entry["id"])

    def test_blas_does_not_reach_init(self):
        """The contract leaves `init` unchanged: weights are mode-independent."""
        entry = self._archived()[0]
        run_cell = self._run_cell()
        self.assertEqual(
            run_cell.init_command("BIN", {**entry, "numerics": "blas"}, Path("w"), Path("o")),
            run_cell.init_command("BIN", entry, Path("w"), Path("o")))

    def test_an_unknown_mode_is_refused_before_anything_runs(self):
        entry = self._archived()[0]
        for bad in ("fast", "BLAS", ""):
            with self.assertRaises(SystemExit) as caught:
                self._train({**entry, "numerics": bad})
            self.assertIn("not exact or blas", str(caught.exception))

    def test_the_archived_plan_regenerates_byte_identically(self):
        generated = {c["id"]: c for c in plan_cells.wave29_the_asymmetry_has_its_own_bar()}
        archived = self._archived()
        self.assertEqual(sorted(generated), sorted(e["id"] for e in archived))
        self.assertEqual([json.dumps(e, sort_keys=True) for e in archived],
                         [json.dumps(generated[e["id"]], sort_keys=True) for e in archived])

    def test_planned_exact_cells_carry_no_numerics_key_or_id_token(self):
        plain = plan_cells.cell("wT", "ff+fixed", 128, 2, 5)
        for numerics in (None, "exact"):
            same = plan_cells.cell("wT", "ff+fixed", 128, 2, 5, numerics=numerics)
            self.assertEqual(same, plain)
        self.assertNotIn("numerics", plain)
        self.assertNotIn("blas", plain["id"])

    def test_a_planned_blas_cell_is_distinct_and_flagged(self):
        plain = plan_cells.cell("wT", "ff+fixed", 128, 2, 5)
        blas = plan_cells.cell("wT", "ff+fixed", 128, 2, 5, numerics="blas")
        self.assertNotEqual(blas["id"], plain["id"])
        self.assertTrue(blas["id"].endswith("__blas__s5"), blas["id"])
        self.assertEqual(blas["numerics"], "blas")
        self.assertEqual({k: v for k, v in blas.items() if k not in ("id", "numerics")},
                         {k: v for k, v in plain.items() if k != "id"})
        self.assertEqual(self._train(blas)[-2:], ["--numerics", "blas"])

    def test_a_determinism_cell_name_parses_with_the_bridge_analysers_pattern(self):
        # Copied from analyse_fast_numerics_bridge.py (numerics/bridge 01a0665),
        # not imported across branches.
        det_name = re.compile(r"__t(\d+)__r(\d+)\.json$")
        for threads, rerun in ((1, 1), (16, 2)):
            planned = plan_cells.cell("wT", "ff+fixed", 128, 2, 5, threads=threads, rerun=rerun)
            found = det_name.search(planned["id"] + ".json")
            self.assertIsNotNone(found, planned["id"])
            self.assertEqual((int(found.group(1)), int(found.group(2))), (threads, rerun))
            self.assertEqual((planned["threads"], planned["rerun"]), (threads, rerun))
        plain = plan_cells.cell("wT", "ff+fixed", 128, 2, 5)
        self.assertIsNone(det_name.search(plain["id"] + ".json"))
        self.assertNotIn("threads", plain)
        self.assertNotIn("rerun", plain)

    def test_a_determinism_cell_differs_from_its_plain_twin_only_by_suffix_and_keys(self):
        plain = plan_cells.cell("wT", "ff+fixed", 128, 2, 5)
        det = plan_cells.cell("wT", "ff+fixed", 128, 2, 5, threads=16, rerun=2)
        self.assertEqual(det["id"], plain["id"] + "__t16__r2")
        self.assertEqual({k: v for k, v in det.items() if k not in ("id", "threads", "rerun")},
                         {k: v for k, v in plain.items() if k != "id"})

    def test_threads_and_rerun_go_together_and_are_validated(self):
        for kwargs in ({"threads": 1}, {"rerun": 1}, {"threads": 0, "rerun": 1},
                       {"threads": 1, "rerun": -1}, {"threads": "16", "rerun": 1}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                plan_cells.cell("wT", "ff+fixed", 128, 2, 5, **kwargs)

    def test_rayon_threads_follow_the_cell_only_when_it_names_them(self):
        run_cell = self._run_cell()
        base = {"PATH": "/x"}
        for entry in self._archived():
            env = run_cell.cell_env(entry, base, "7")
            self.assertEqual(env, {"PATH": "/x", "BINN_CAMPAIGN_AUTHORIZED": "1",
                                   "RAYON_NUM_THREADS": "7"}, entry["id"])
        det = plan_cells.cell("wT", "ff+fixed", 128, 2, 5, threads=1, rerun=1)
        self.assertEqual(run_cell.cell_env(det, base, "7")["RAYON_NUM_THREADS"], "1")
        with self.assertRaises(SystemExit):
            run_cell.cell_env({"id": "x", "threads": 0}, base, "7")

    def test_a_determinism_cell_adds_no_flag_to_its_command_line(self):
        entry = self._archived()[0]
        self.assertEqual(self._train({**entry, "threads": 1, "rerun": 1}), self._train(entry))

    def test_planning_an_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            plan_cells.cell("wT", "ff+fixed", 128, 2, 5, numerics="fast")

    def test_a_cell_must_have_run_the_mode_its_plan_asked_for(self):
        import cell_validity
        base = {"mechanical_status": "COMPLETE", "non_finite_events": 0,
                "classes_predicted": 20, "majority_prediction": 0.1,
                "silent_fraction": 0.1, "saturated_fraction": 0.0,
                "accuracy": 0.83, "temporal_condition": "intact"}
        blas_cell = {**base, "numerics": "blas", "numerics_platform": "macOS 26.1 (25B78)"}
        self.assertEqual(cell_validity.validity_problems(blas_cell, {"numerics": "blas"}), [])
        self.assertEqual(cell_validity.validity_problems(base, {"numerics": "exact"}), [])
        self.assertEqual(cell_validity.validity_problems(base, {}), [])
        for cell_, wanted in ((base, "blas"), (blas_cell, "exact")):
            problems = cell_validity.validity_problems(cell_, {"numerics": wanted})
            self.assertTrue(any("plan asked for" in p and "numerics" in p for p in problems),
                            (wanted, problems))


class PerSeedTemporalMaskPlanTest(unittest.TestCase):
    """Per-seed perturbation masks are opt-in and preserve archived plans byte-identically."""

    def test_archived_wave_plans_remain_fixed_and_byte_identical(self):
        # Every archived wave with manipulated cells keeps temporal_seed=5170001
        # and emits no `ts...` token in its cell id.
        for name, generator in plan_cells.WAVES.items():
            for entry in generator():
                if entry["temporal"] != "intact":
                    self.assertEqual(entry["temporal_seed"], 5170001, f"{name}: {entry['id']}")
                    self.assertNotIn("__ts", entry["id"], f"{name}: {entry['id']}")
        # Explicit fixed mode matches the default byte-for-byte.
        default_entry = cell("w1", "ff+fixed+attn", 128, 400, 5170001,
                             attn_dim=32, attn_layers=1, temporal="bin-shuffled")
        fixed_entry = cell("w1", "ff+fixed+attn", 128, 400, 5170001,
                           attn_dim=32, attn_layers=1, temporal="bin-shuffled",
                           temporal_seed_mode="fixed")
        self.assertEqual(json.dumps(default_entry, sort_keys=True),
                         json.dumps(fixed_entry, sort_keys=True))

    def test_per_seed_mode_assigns_distinct_temporal_seeds_and_tags_id(self):
        entries = [
            cell("w30", "ff+fixed+attn", 128, 400, s,
                 attn_dim=32, attn_layers=4, temporal="bin-shuffled",
                 temporal_seed_mode="per-seed")
            for s in plan_cells.SEEDS
        ]
        t_seeds = [e["temporal_seed"] for e in entries]
        self.assertEqual(len(set(t_seeds)), len(plan_cells.SEEDS))
        for e in entries:
            self.assertNotEqual(e["temporal_seed"], 5170001)
            self.assertIn(f"__ts{e['temporal_seed']}__", e["id"])
            self.assertTrue(e["id"].endswith(f"__s{e['seed']}"))

        # Intact cells under per-seed mode carry no temporal_seed and no ts token.
        intact = cell("w30", "ff+fixed+attn", 128, 400, 5170001,
                      attn_dim=32, attn_layers=4, temporal="intact",
                      temporal_seed_mode="per-seed")
        self.assertIsNone(intact["temporal_seed"])
        self.assertNotIn("__ts", intact["id"])

    def test_confirmatory_cell_defaults_to_per_seed_and_val_speakers(self):
        c1 = plan_cells.confirmatory_cell("w30", "ff+fixed+attn", 128, 400, 5170001,
                                          attn_dim=32, attn_layers=4, temporal="spike-dropout-p90")
        c2 = plan_cells.confirmatory_cell("w30", "ff+fixed+attn", 128, 400, 5170002,
                                          attn_dim=32, attn_layers=4, temporal="spike-dropout-p90")
        self.assertNotEqual(c1["temporal_seed"], c2["temporal_seed"])
        self.assertEqual(c1["val_speakers"], list(plan_cells.DEFAULT_VAL_SPEAKERS))
        self.assertIn("__val6-7__", c1["id"])

    def test_invalid_modes_are_refused_and_probe_split_is_forwarded(self):
        import run_cell
        with self.assertRaises(ValueError):
            cell("w30", "ff+fixed", 128, 10, 5170001, temporal_seed_mode="random")
        with self.assertRaises(ValueError):
            cell("w30", "ff+fixed", 128, 10, 5170001, probe_split="train")

        base = cell("w30", "ff+fixed+attn", 128, 10, 5170001,
                    attn_dim=32, attn_layers=1, probe_epochs=[1, 5])
        with_split = cell("w30", "ff+fixed+attn", 128, 10, 5170001,
                          attn_dim=32, attn_layers=1, probe_epochs=[1, 5],
                          probe_split="validation")
        cmd_base = run_cell.train_command("bin", base, Path("w"), Path("o"), Path("work"), "ev", base["id"])
        cmd_split = run_cell.train_command("bin", with_split, Path("w"), Path("o"), Path("work"), "ev", with_split["id"])
        self.assertNotIn("--probe-split", cmd_base)
        self.assertEqual(cmd_split[cmd_split.index("--probe-split") + 1], "validation")


if __name__ == "__main__":
    unittest.main(verbosity=2)
