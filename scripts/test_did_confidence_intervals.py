#!/usr/bin/env python3
"""Tests for `scripts/did_confidence_intervals.py`.

An interval table is only worth having if its point estimates are the published
ones and its row set is the coverage report's. The failures this guards against
are a lookup that resolves the wrong arm (and still prints a plausible number)
and a point that quietly drops out of the table.

Run: python3 scripts/test_did_confidence_intervals.py
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "did_confidence_intervals", ROOT / "scripts/did_confidence_intervals.py")
DCI = importlib.util.module_from_spec(spec)
sys.modules["did_confidence_intervals"] = DCI
spec.loader.exec_module(DCI)

TOL = 5e-5
ANCHOR = ("published-2ms", "adjacent-sum-5")

#: Loading the corpus is the slow part; the bootstrap is run small here and at
#: full size only in the determinism test.
ROWS = DCI.compute(DCI.build_rows(), resamples=500)


def find(hidden, contract, geometry, depth, budget, condition="bin-shuffled"):
    hits = [r for r in ROWS if (r.hidden, r.contract, r.geometry, r.depth,
                                r.budget, r.condition)
            == (hidden, contract, geometry, depth, budget, condition)]
    if len(hits) != 1:
        raise AssertionError(f"{len(hits)} rows for h{hidden}/{contract}/"
                             f"{geometry}/{depth}/e{budget}/{condition}")
    return hits[0]


class PublishedValuesReproduce(unittest.TestCase):
    def check(self, row, n, gain, shuffled, did):
        s = row.stats
        self.assertEqual(s["n"], n)
        self.assertAlmostEqual(s["gain_intact"], gain, delta=TOL)
        if shuffled is not None:
            self.assertAlmostEqual(s["gain_shuffled"], shuffled, delta=TOL)
        self.assertAlmostEqual(s["did"], did, delta=TOL)

    def test_wave22_h512_l1(self):
        self.check(find(512, *ANCHOR, "d32l1", 400), 12, 0.0043, -0.0850, 0.0893)

    def test_wave22_h1024_l1(self):
        self.check(find(1024, *ANCHOR, "d32l1", 400), 12, -0.0159, -0.0834, 0.0675)

    def test_anchor_n32(self):
        self.check(find(128, *ANCHOR, "d32l4", 400), 32, 0.1275, None, 0.1205)


class AgreesWithTheOwningAnalyser(unittest.TestCase):
    """Each row's DiD, n and positive count equal the frozen analyser's own."""

    def test_every_row_matches_its_source(self):
        w21, _ = DCI.W21.index((DCI.W21.ARCHIVE_V2, DCI.W21.ARCHIVE_V1))
        w22, _ = DCI.W22.index([DCI.W22.ARCHIVE_V1, DCI.W22.ARCHIVE_V2])
        w24, _ = DCI.W24.index([DCI.W24.ARCHIVE_V2])
        w25, _ = DCI.W25.index([DCI.W25.ARCHIVE_V2])
        checked = 0
        for row in ROWS:
            point = (row.hidden, row.contract, row.geometry)
            if row.condition != "bin-shuffled" or row.source.startswith("wave 1"):
                continue
            if row.source.startswith("W21"):
                expected = DCI.W21.did(w21, *point)
            elif row.source.startswith("W22"):
                expected = DCI.W22.did(w22, *point, row.depth)
            elif row.source.startswith("W24"):
                expected = DCI.W24.did(w24, 100, *point, row.depth, "bin-shuffled")
            elif row.source.startswith("W25"):
                rate = (DCI.W25.W24 if point in DCI.W25.RATE_FROM_W24
                        else DCI.W25.THIS)
                expected = DCI.W25.did(
                    w25, "bin-shuffled", epochs=100, hidden=row.hidden,
                    contract=row.contract, geometry=row.geometry, depth=row.depth,
                    intact_wave=DCI.W25.THIS, treated_wave=DCI.W25.THIS,
                    rate_intact_wave=rate, rate_treated_wave=rate)
            else:
                self.fail(f"unrecognised source {row.source!r}")
            value, positive, pairs = expected
            with self.subTest(row=(point, row.depth, row.budget)):
                self.assertAlmostEqual(row.stats["did"], value, delta=1e-12)
                self.assertEqual(row.stats["positive"], positive)
                self.assertEqual(row.stats["n"], pairs)
            checked += 1
        self.assertEqual(checked, 41)  # 42 bin-shuffled rows less the one wave-1 row

    def test_hidden_shuffled_matches_wave27(self):
        cells, _, _ = DCI.W27.index(DCI.V3)
        value, positive, n = DCI.W27.did(cells, "w27hid", "hidden-shuffled")
        row = find(128, *ANCHOR, "d32l4", 400, "hidden-shuffled")
        self.assertAlmostEqual(row.stats["did"], value, delta=1e-12)
        self.assertEqual((row.stats["positive"], row.stats["n"]), (positive, n))

    def test_did_is_the_difference_of_the_gains(self):
        for row in ROWS:
            s = row.stats
            self.assertAlmostEqual(s["did"], s["gain_intact"] - s["gain_shuffled"],
                                   delta=1e-12)


class NoSilentDrops(unittest.TestCase):
    def test_every_coverage_point_is_in_the_output_at_both_budgets(self):
        coverage = DCI.MC.coverage(DCI.MC.read(DCI.MC.DEFAULT_ROOTS))
        self.assertEqual(len(coverage), 21)
        table, _ = DCI.render(ROWS)
        text = "\n".join(table)
        for (hidden, contract, geometry), depth, *_ in coverage:
            for budget in (400, 100):
                lead = (f"| {hidden} | `{contract}` | `{geometry}` | {depth} "
                        f"| e{budget} | bin-shuffled |")
                with self.subTest(point=(hidden, contract, geometry, depth, budget)):
                    self.assertEqual(text.count(lead), 1)

    def test_rows_follow_coverage_order(self):
        coverage = DCI.MC.coverage(DCI.MC.read(DCI.MC.DEFAULT_ROOTS))
        order = [(p, d) for p, d, *_ in coverage]
        seen = []
        for row in ROWS:
            key = ((row.hidden, row.contract, row.geometry), row.depth)
            if not seen or seen[-1] != key:
                seen.append(key)
        self.assertEqual(seen, order)

    def test_an_unpaired_point_is_printed_not_dropped(self):
        row = DCI.Row(64, "x", "y", "d1l1", 400, "", reason="nothing here")
        table, _ = DCI.render([row])
        self.assertIn("not paired: nothing here", table[-1])


class Bootstrap(unittest.TestCase):
    def test_deterministic(self):
        rows = [r for r in ROWS if r.hidden == 512 and r.depth == "d32l1"]
        first = [DCI.bootstrap(r.quads, random.Random(DCI.RNG_SEED)) for r in rows]
        second = [DCI.bootstrap(r.quads, random.Random(DCI.RNG_SEED)) for r in rows]
        self.assertEqual(first, second)
        a = DCI.render(DCI.compute(DCI.build_rows(), resamples=300))
        b = DCI.render(DCI.compute(DCI.build_rows(), resamples=300))
        self.assertEqual(a, b)

    def test_intervals_contain_the_point_estimate(self):
        for row in ROWS:
            for name in ("gain_intact", "gain_shuffled", "did"):
                lo, hi = row.stats[name + "_ci"]
                with self.subTest(row=(row.hidden, row.depth, row.budget, name)):
                    self.assertLessEqual(lo, row.stats[name])
                    self.assertLessEqual(row.stats[name], hi)

    def test_fabricated_quadruples_give_the_known_means(self):
        seeds = range(1, 11)
        # gain intact = 0.10 + 0.01 s, gain shuffled = 0.02 s - 0.05
        ai = {s: 0.80 + 0.01 * s for s in seeds}
        ri = {s: 0.70 for s in seeds}
        ax = {s: 0.60 + 0.02 * s for s in seeds}
        rx = {s: 0.65 for s in seeds}
        rx[99] = ai[99] = 0.5  # a seed missing from two arms must not enter
        quads = DCI.quadruples(ai, ax, ri, rx)
        self.assertEqual(sorted(quads), list(seeds))
        stats = DCI.bootstrap(quads, random.Random(0), resamples=2000)
        self.assertEqual(stats["n"], 10)
        self.assertAlmostEqual(stats["gain_intact"], 0.155, delta=1e-12)
        self.assertAlmostEqual(stats["gain_shuffled"], 0.06, delta=1e-12)
        self.assertAlmostEqual(stats["did"], 0.095, delta=1e-12)
        # DiD per seed = 0.15 - 0.01 s: positive for every s < 15.
        self.assertEqual(stats["positive"], 10)

    def test_constant_quadruples_give_a_zero_width_interval(self):
        quads = {s: (0.1, 0.02, 0.08) for s in range(12)}
        stats = DCI.bootstrap(quads, random.Random(1), resamples=200)
        for name, value in (("gain_intact", 0.1), ("gain_shuffled", 0.02), ("did", 0.08)):
            lo, hi = stats[name + "_ci"]
            self.assertAlmostEqual(lo, value, delta=1e-12)
            self.assertAlmostEqual(hi, value, delta=1e-12)

    def test_percentile_indices(self):
        values = list(range(10_000))
        self.assertEqual(DCI.percentile_interval(values), (250, 9749))

    def test_corrected_percentile_indices(self):
        # alpha = 0.05 / 42: each tail is floor(0.000595 * 100,000) = 59 draws.
        values = list(range(100_000))
        self.assertEqual(DCI.percentile_interval(values, 0.05 / 42), (59, 99_940))

    def test_a_tail_of_no_draws_is_refused(self):
        """At 1,000 resamples a 0.05/42 tail holds 0.6 of a draw, and indexing
        element 0 would report the sample minimum as a bound."""
        with self.assertRaises(ValueError):
            DCI.percentile_interval(list(range(1_000)), 0.05 / 42)

    def test_no_gain_flag(self):
        flagged = {(r.hidden, r.depth, r.budget) for r in ROWS
                   if r.stats["gain_intact_ci"][0] < DCI.NO_GAIN_BAR}
        self.assertIn((512, "d32l1", 400), flagged)
        self.assertNotIn((128, "d32l4", 400), flagged)
        table, _ = DCI.render([find(512, *ANCHOR, "d32l1", 400)])
        # The lower-bound criterion carries its own name; "no gain to lose"
        # is the paper's point-estimate mark (†), a different, smaller set.
        self.assertIn("gain interval reaches below the bar", table[-1])
        self.assertNotIn("no gain to lose", table[-1])


class ShareOfTheGain(unittest.TestCase):
    """The anchor's share (DiD / intact gain), which the paper prints with its
    interval as a one-point measurement since 2026-09-29."""

    def test_fabricated_quadruples_give_the_known_ratio(self):
        quads = {s: (0.10, 0.02, 0.08) for s in range(6)}
        point, (lo, hi) = DCI.share_of_gain(quads, random.Random(1), resamples=200)
        self.assertAlmostEqual(point, 0.8)
        self.assertAlmostEqual(lo, 0.8)
        self.assertAlmostEqual(hi, 0.8)

    def test_no_positive_gain_is_refused_not_reported(self):
        quads = {0: (-0.02, -0.10, 0.08), 1: (0.01, -0.05, 0.06)}
        with self.assertRaises(ValueError):
            DCI.share_of_gain(quads, random.Random(1), resamples=50)

    def test_the_anchor_share_is_the_published_ratio(self):
        row = DCI.anchor_row(ROWS)
        self.assertEqual(len(row.quads), 32)
        point, (lo, hi) = DCI.share_of_gain(row.quads, random.Random(1), resamples=500)
        self.assertAlmostEqual(point, 0.1205 / 0.1275, delta=2e-3)
        self.assertLess(lo, point)
        self.assertLess(point, hi)


class FamilyWise(unittest.TestCase):
    """Bonferroni over the paper's contrasts. Until 2026-09-29 the paper said
    only that a corrected interval "would likely cross" the bar."""

    @classmethod
    def setUpClass(cls):
        # Depends only on each row's seed quadruples, not on the resample
        # count ROWS was computed at, so it equals the full-size run.
        cls.alpha, cls.corrected = DCI.familywise(ROWS)

    def test_the_archived_record_is_current(self):
        record = ROOT / "results/DID_FAMILYWISE_2026-09-29.md"
        self.assertEqual(record.read_text(),
                         DCI.familywise_document(self.alpha, self.corrected),
                         "regenerate it with --familywise --markdown")

    def test_the_family_is_the_paired_bin_shuffled_rows(self):
        paired = DCI.Row(128, "published-2ms", "adjacent-sum-5", "d32l4", 400, "t",
                         quads={s: (0.1 + 0.01 * s, 0.0, 0.1) for s in range(12)})
        other = DCI.Row(128, "published-2ms", "adjacent-sum-5", "d32l4", 400, "t",
                        condition="hidden-shuffled", quads=paired.quads)
        unpaired = DCI.Row(256, "published-2ms", "adjacent-sum-5", "d32l4", 400, "t",
                           reason="no cells")
        rows = DCI.compute([paired, other, unpaired], resamples=50)
        alpha, corrected = DCI.familywise(rows, resamples=2_000)
        self.assertEqual([r for r, _ in corrected], [paired])
        self.assertAlmostEqual(alpha, 0.05)

    def test_an_empty_family_is_refused(self):
        with self.assertRaises(ValueError):
            DCI.familywise([])

    def test_the_manuscript_prints_these_counts(self):
        s = DCI.familywise_summary(self.corrected)
        self.assertEqual(s["family"], 42)
        draft = (ROOT / "results/PAPER_DRAFT.md").read_text()
        para = draft.split("**Statistics.**", 1)[1].split("\n\n", 1)[0]
        para = " ".join(para.split())
        g = s["gain_points"]
        for phrase in (
                f"Bonferroni over the {s['family']} point-and-budget contrasts",
                f"$\\alpha = 0.05/{s['family']}$, {DCI.FAMILYWISE_RESAMPLES:,} resamples",
                f"stays above zero at all {s['did_above_zero']}",
                f"above the +0.03 bar at {s['did_above_bar']} of {s['family']}",
                f"At the {g} points with a gain to lose it stays above zero at all "
                f"{s['gain_points_did_above_zero']}",
                f"above the bar at {s['gain_points_did_above_bar']} of {g}",
                f"above the bar at {s['gain_points_gain_above_bar']} of those {g} "
                f"points and above zero at {s['gain_points_gain_above_zero']}"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, para)
        # "At all N" is only true when N is the whole set.
        self.assertEqual(s["did_above_zero"], s["family"])
        self.assertEqual(s["gain_points_did_above_zero"], g)

    def test_the_named_exceptions_are_the_only_ones(self):
        gain = [(r, s) for r, s in self.corrected if s["gain_intact"] >= DCI.NO_GAIN_BAR]
        below_bar = [(r.hidden, r.depth, r.budget, round(s["did_ci"][0], 3))
                     for r, s in gain if s["did_ci"][0] <= DCI.NO_GAIN_BAR]
        self.assertEqual(below_bar, [(1024, "d32l2", 100, 0.022)])
        no_gain = [(r.hidden, r.depth, r.budget) for r, s in gain
                   if s["gain_intact_ci"][0] <= 0]
        self.assertEqual(no_gain, [(768, "d32l4", 400)])


class TheManuscriptCarriesThisTable(unittest.TestCase):
    """Appendix K of the manuscript is this script's `--paper` output.

    The number sweep reads four-decimal values, and the appendix prints three,
    so without this test a hand edit to the table -- or a change to the cells
    -- would pass every other gate. Computed at the full resample count and the
    fixed RNG seed, exactly as `--paper` computes it."""

    def test_appendix_k_is_the_script_output_verbatim(self):
        table = DCI.paper_table(DCI.compute(DCI.build_rows()))
        draft = (ROOT / "results/PAPER_DRAFT.md").read_text()
        self.assertIn("## Appendix K — Every operating point, with intervals", draft)
        section = draft.split("## Appendix K — Every operating point, with intervals", 1)[1]
        section = section.split("\n## ", 1)[0]
        printed = "\n".join(line for line in section.splitlines() if line.startswith("|"))
        self.assertEqual(printed, table,
                         "Appendix K differs from `did_confidence_intervals.py "
                         "--paper`; regenerate the table rather than editing it")

    def test_the_paper_table_has_every_point_at_both_budgets(self):
        table = DCI.paper_table(ROWS)
        self.assertEqual(len(table.splitlines()) - 2, 42)

    def test_an_unpaired_point_stops_the_paper_table(self):
        broken = DCI.Row(hidden=128, contract="published-2ms",
                         geometry="adjacent-sum-5", depth="d32l4", budget=400,
                         source="test", reason="no cells")
        with self.assertRaises(ValueError):
            DCI.paper_table([broken])


class TwoWayClusteredBootstrapAndV4(unittest.TestCase):
    """Tests for two-way `(temporal_seed, seed)` bootstrap, Wave 29, and v4 ingestion."""

    def test_two_way_bootstrap_is_deterministic_and_zero_width_on_constant(self):
        crossed = {(m, s): (0.12, 0.02, 0.10) for m in (1, 2, 3, 4) for s in range(6)}
        a = DCI.two_way_clustered_bootstrap(crossed, random.Random(7), resamples=400)
        b = DCI.two_way_clustered_bootstrap(crossed, random.Random(7), resamples=400)
        self.assertEqual(a, b)
        self.assertEqual(a["n"], 24)
        self.assertEqual(a["n_masks"], 4)
        self.assertEqual(a["n_seeds"], 6)
        self.assertEqual(a["cluster_method"], "two-way")
        self.assertFalse(a["single_mask"])
        for name, val in (("gain_intact", 0.12), ("gain_shuffled", 0.02), ("did", 0.10)):
            lo, hi = a[name + "_ci"]
            self.assertAlmostEqual(a[name], val, delta=1e-12)
            self.assertAlmostEqual(lo, val, delta=1e-12)
            self.assertAlmostEqual(hi, val, delta=1e-12)

    def test_two_way_bootstrap_reflects_mask_variance(self):
        # Pure mask-level variation across 4 masks, zero seed-level variation within a mask.
        mask_effects = {10: 0.02, 20: 0.06, 30: 0.14, 40: 0.18}
        crossed = {(m, s): (0.15, 0.15 - eff, eff)
                   for m, eff in mask_effects.items() for s in range(8)}
        stats = DCI.two_way_clustered_bootstrap(crossed, random.Random(42), resamples=2000)
        self.assertAlmostEqual(stats["did"], 0.10, delta=1e-12)
        lo, hi = stats["did_ci"]
        # Seed-only bootstrap over identical seeds would have zero width; two-way must be wide.
        self.assertGreater(hi - lo, 0.05)
        self.assertLess(lo, stats["did"])
        self.assertLess(stats["did"], hi)

    def test_single_mask_flag_is_set_when_one_mask_exists(self):
        crossed = {(0, s): (0.10 + 0.01 * s, 0.02, 0.08 + 0.01 * s) for s in range(12)}
        stats = DCI.two_way_clustered_bootstrap(crossed, random.Random(3), resamples=500)
        self.assertTrue(stats["single_mask"])
        self.assertEqual(stats["n_masks"], 1)
        self.assertEqual(stats["n_seeds"], 12)

    def test_wave29_row_matches_analyse_wave29_and_flags_single_mask(self):
        row = DCI.wave29_row()
        self.assertEqual(row.contract, "published-2ms")
        self.assertEqual(row.condition, "spike-dropout-p90")
        cells, _ = DCI.W29.index(DCI.W29_LOCAL)
        mean_did, _below_plus, _below_minus, n = DCI.W29.did(cells, DCI.W29.PRIMARY_PERCENT)
        self.assertEqual(len(row.quads), n)
        stats = DCI.two_way_clustered_bootstrap(row.crossed_quads, random.Random(0), resamples=500)
        self.assertTrue(stats["single_mask"])
        self.assertEqual(stats["n"], n)
        self.assertAlmostEqual(stats["did"], mean_did, delta=1e-12)
        lo, hi = stats["did_ci"]
        self.assertLessEqual(lo, stats["did"])
        self.assertLessEqual(stats["did"], hi)

    def test_v4_factorial_ingestion_and_strict_contract_isolation(self):
        def make_cell(arm, contract, cond, seed, acc, ts=None, depth=None, readout="centered-position"):
            payload = {
                "mechanical_status": "COMPLETE",
                "non_finite_events": 0,
                "classes_predicted": 20,
                "majority_prediction": 0.10,
                "silent_fraction": 0.01,
                "saturated_fraction": 0.0,
                "accuracy": acc,
                "arm": arm,
                "contract": contract,
                "geometry": "adjacent-sum-5",
                "hidden": 128,
                "epochs": 400,
                "seed": seed,
                "temporal_condition": cond,
            }
            if ts is not None:
                payload["temporal_seed"] = ts
            if cond != "intact":
                payload["temporal_audit"] = {
                    "samples": 100,
                    "relocated_fraction": 0.99,
                    "counts_preserved": True,
                }
            if arm == DCI.ATTN:
                payload["depth"] = depth or "d32l4"
                payload["attn_readout"] = readout
            return payload

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seeds = [5400001, 5400002, 5400003]
            masks = [6400001, 6400002]
            for s in seeds:
                # Intact arms on fixed-t124
                (root / f"v4__attn__intact__s{s}.json").write_text(
                    json.dumps(make_cell(DCI.ATTN, "fixed-t124", "intact", s, 0.85)))
                (root / f"v4__rate__intact__s{s}.json").write_text(
                    json.dumps(make_cell(DCI.RATE, "fixed-t124", "intact", s, 0.72)))
                # A rogue published-2ms intact cell at the same seed must NEVER cross-pair
                (root / f"v4__rate__pub__intact__s{s}.json").write_text(
                    json.dumps(make_cell(DCI.RATE, "published-2ms", "intact", s, 0.10)))
                # Locked-test cell without accuracy must be skipped cleanly
                locked = make_cell(DCI.ATTN, "fixed-t124", "bin-shuffled", s, 0.50, ts=9999999)
                del locked["accuracy"]
                locked["test_locked"] = True
                (root / f"v4__attn__locked__ts9999999__s{s}.json").write_text(json.dumps(locked))
                for m_idx, ts in enumerate(masks):
                    # Treated arms on fixed-t124
                    (root / f"v4__attn__shuf__ts{ts}__s{s}.json").write_text(
                        json.dumps(make_cell(DCI.ATTN, "fixed-t124", "bin-shuffled", s,
                                             0.70 + 0.01 * m_idx, ts=ts)))
                    (root / f"v4__rate__shuf__ts{ts}__s{s}.json").write_text(
                        json.dumps(make_cell(DCI.RATE, "fixed-t124", "bin-shuffled", s,
                                             0.68, ts=ts)))
            rows = DCI.compute_v4(DCI.load_v4_factorial(root), resamples=400)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row.contract, "fixed-t124")
            self.assertEqual(row.condition, "bin-shuffled")
            self.assertEqual(row.stats["n_masks"], 2)
            self.assertEqual(row.stats["n_seeds"], 3)
            self.assertEqual(row.stats["n"], 6)
            self.assertFalse(row.stats["single_mask"])
            # gain_intact = 0.85 - 0.72 = 0.13 (proves published-2ms 0.10 did NOT leak in)
            self.assertAlmostEqual(row.stats["gain_intact"], 0.13, delta=1e-12)
            # gain_shuffled = mean(0.02, 0.03) = 0.025 -> DiD = 0.105
            self.assertAlmostEqual(row.stats["did"], 0.105, delta=1e-12)
            table, footnotes = DCI.render_v4(rows)
            self.assertIn("`fixed-t124`", "\n".join(table))
            self.assertIn("two-way", "\n".join(table))
            self.assertTrue(footnotes)


if __name__ == "__main__":
    unittest.main()
