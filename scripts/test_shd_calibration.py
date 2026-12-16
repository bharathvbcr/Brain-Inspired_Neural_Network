#!/usr/bin/env python3
"""Mechanical tests for the SHD calibration harness."""

from __future__ import annotations

import contextlib
import json
import sys
import re
import tempfile
from pathlib import Path
import unittest

# `from scripts...` is an absolute package import, so the REPOSITORY ROOT has to
# be importable - not `scripts/`, which is what running this file directly puts
# on the path. Without this the file raises `No module named 'scripts'` and can
# only be run as `python3 -m scripts.test_shd_calibration` from the root, which
# is not how any gate invokes it. It was unreachable for that reason until
# 2026-08-23, and unreachable because no gate ran it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from scripts.shd_calibration.data import (
    Contract,
    frame_events,
    fixture_samples,
    read_event_cache,
    write_fixture_cache,
)
from scripts.shd_calibration.reference import (
    parse_historical_validation_curve,
    verify_clean_source,
)
from scripts.shd_calibration.runner import (
    MATRIX_CELLS,
    ROOT,
    RUST_BINARY,
    SEEDS,
    all_cells,
    matrix_verdict,
    reference_fingerprint_matches,
    reference_source_fingerprint,
    relevant_source_fingerprint,
)


class DataContractTests(unittest.TestCase):
    def test_fixture_cache_roundtrip_and_all_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.events"
            write_fixture_cache(path)
            samples = read_event_cache(path)
        self.assertEqual([sample.label for sample in samples], list(range(20)))
        self.assertTrue(all(len(sample.times) == 6 for sample in samples))

    def test_published_count_preservation_and_alignment(self) -> None:
        framed = frame_events(
            fixture_samples()[0], Contract("published", 10), "channels-700"
        )
        self.assertEqual(framed.retained_events, 6)
        self.assertEqual(framed.clipped_events, 0)
        self.assertEqual(framed.frames[0], [(0, np.float32(2.0))])

    def test_fixed_window_clips_instead_of_saturating(self) -> None:
        framed = frame_events(fixture_samples()[0], Contract("fixed", 100), "channels-700")
        self.assertEqual(framed.valid_steps, 100)
        self.assertEqual(framed.retained_events, 5)
        self.assertEqual(framed.clipped_events, 1)

    def test_frequency_sum_is_adjacent_nonoverlapping(self) -> None:
        framed = frame_events(
            fixture_samples()[0], Contract("published", 10), "adjacent-sum-5"
        )
        self.assertEqual(framed.n_inputs, 140)
        self.assertEqual(framed.frames[1], [(0, np.float32(1.0))])
        self.assertEqual(framed.frames[2], [(1, np.float32(1.0))])


class ProtocolTests(unittest.TestCase):
    def test_matrix_has_exactly_438_unique_cells(self) -> None:
        cells = all_cells()
        self.assertEqual(len(cells), MATRIX_CELLS)
        self.assertEqual(len(cells), 438)
        self.assertEqual(len({cell.id for cell in cells}), 438)
        attn_cells = [cell for cell in cells if cell.arm == "ff+fixed+attn"]
        self.assertEqual(len(attn_cells), 6)
        self.assertEqual({cell.seed for cell in attn_cells}, set(SEEDS))
        self.assertEqual({cell.backend for cell in attn_cells}, {"python", "rust"})
        for cell in attn_cells:
            self.assertEqual(cell.contract, "published-2ms")
            self.assertEqual(cell.geometry, "adjacent-sum-5")
            self.assertEqual(cell.hidden, 128)
            self.assertEqual(cell.epochs, 400)
            self.assertEqual((cell.attn_dim, cell.attn_layers), (32, 4))
            self.assertTrue(cell.id.endswith("__ff-fixed-attn__d32l4"))

    def test_clean_reference_has_one_post_training_test_read(self) -> None:
        verify_clean_source(ROOT / "scripts/shd_calibration/reference_clean_main.py")

    def test_historical_parser_ignores_best_accuracy(self) -> None:
        log = "\n".join(
            (
                "=====> Epoch 0 : ",
                "Loss Train = 1.000  |  Acc Train = 10.00%",
                "Loss Valid = 0.900  |  Acc Valid = 20.00%  |  Best Acc Valid = 99.00%",
                "=====> Epoch 1 : ",
                "Loss Train = 0.500  |  Acc Train = 50.00%",
                "Loss Valid = 0.400  |  Acc Valid = 60.00%  |  Best Acc Valid = 99.50%",
            )
        )
        self.assertEqual(
            parse_historical_validation_curve(log, expected_epochs=2),
            [0.20, 0.60],
        )

    def test_historical_parser_requires_contiguous_epoch_coverage(self) -> None:
        log = "\n".join(
            (
                "=====> Epoch 1 : ",
                "Loss Train = 0.500  |  Acc Train = 50.00%",
                "Loss Valid = 0.400  |  Acc Valid = 60.00%  |  Best Acc Valid = 99.50%",
            )
        )
        with self.assertRaisesRegex(RuntimeError, "epoch coverage mismatch"):
            parse_historical_validation_curve(log, expected_epochs=2)



class ReferenceFingerprintScopeTests(unittest.TestCase):
    """A fingerprint is only meaningful with the path set it was computed over.

    `AMENDMENT_2026-08-03_REFERENCE_FINGERPRINT_SCOPE.md` was withdrawn for
    assuming a narrow fingerprint could be compared against a value frozen under
    the broad scope. They are outputs of different functions over different
    inputs. The forward-only narrowing registered in
    `AMENDMENT_2026-08-22_REFERENCE_FINGERPRINT_SCOPE_FORWARD.md` must not repeat
    that, and these tests are what stops it.
    """

    def test_the_two_scopes_are_actually_different(self) -> None:
        """If they ever coincided, every test below would pass vacuously."""
        self.assertNotEqual(
            relevant_source_fingerprint(),
            reference_source_fingerprint(),
            "the broad and narrow scopes produced the same fingerprint; the "
            "path sets must have converged and the distinction is now empty",
        )

    def test_an_artifact_declaring_no_scope_is_checked_against_the_broad_one(
        self,
    ) -> None:
        """Every reference frozen before 2026-08-22 declares nothing. The
        narrowing must not validate a single one of them."""
        self.assertTrue(
            reference_fingerprint_matches(
                {"source_fingerprint": relevant_source_fingerprint()}
            )
        )
        self.assertFalse(
            reference_fingerprint_matches(
                {"source_fingerprint": reference_source_fingerprint()}
            ),
            "an undeclared artifact was accepted on the narrow fingerprint, "
            "which is exactly the error that withdrew the 08-03 amendment",
        )

    def test_the_six_archived_references_are_still_rejected(self) -> None:
        """The change is non-retroactive, asserted against the real artifacts
        rather than argued. All six fail on fingerprint and only on fingerprint;
        this pins that the narrowing did not quietly let them through."""
        # The *archived* set. `reference-manifests/` held these until the
        # 2026-08-23 re-run replaced its contents with six freshly-produced
        # artifacts that legitimately declare `fingerprint_scope: reference`;
        # this test kept reading that path and started asserting the opposite of
        # what it means. The superseded artifacts are the ones that must stay
        # rejected, and they live here.
        manifests = ROOT / (
            "results/shd_instrument_v4/references-superseded-2026-07-27"
            "/reference-manifests"
        )
        if not manifests.is_dir():
            self.skipTest("reference manifests are not present in this checkout")
        seen = 0
        for mode in ("clean", "historical"):
            for seed in (5170001, 5170002, 5170003):
                path = manifests / f"{mode}-seed-{seed}.json"
                if not path.is_file():
                    continue
                seen += 1
                manifest = json.loads(path.read_text())
                self.assertNotIn(
                    "fingerprint_scope",
                    manifest,
                    f"{path.name} declares a scope; it predates the amendment",
                )
                self.assertFalse(
                    reference_fingerprint_matches(manifest),
                    f"{path.name} is now accepted. The narrowing was supposed to "
                    "be forward-only, and gate state must not move by accident",
                )
        self.assertEqual(seen, 6, "expected all six archived references")

    def test_a_declared_reference_artifact_is_checked_against_the_narrow_scope(
        self,
    ) -> None:
        self.assertTrue(
            reference_fingerprint_matches(
                {
                    "fingerprint_scope": "reference",
                    "source_fingerprint": reference_source_fingerprint(),
                }
            )
        )
        self.assertFalse(
            reference_fingerprint_matches(
                {
                    "fingerprint_scope": "reference",
                    "source_fingerprint": relevant_source_fingerprint(),
                }
            ),
            "a declared artifact was accepted on the broad fingerprint",
        )

    def test_an_unrecognised_scope_is_refused_rather_than_defaulted(self) -> None:
        """Fail closed. A scope this code does not understand is a reason to
        reject an artifact, never a reason to fall back to whichever check it
        happens to pass."""
        for scope in ("", "narrow", "instrument", None, 7):
            self.assertFalse(
                reference_fingerprint_matches(
                    {
                        "fingerprint_scope": scope,
                        "source_fingerprint": reference_source_fingerprint(),
                    }
                ),
                f"scope {scope!r} was accepted",
            )
            self.assertFalse(
                reference_fingerprint_matches(
                    {
                        "fingerprint_scope": scope,
                        "source_fingerprint": relevant_source_fingerprint(),
                    }
                ),
                f"scope {scope!r} was accepted",
            )


class ReferenceCheckoutLockTests(unittest.TestCase):
    """The lock that stops concurrent reference cells racing on one git clone.

    `ensure_checkout` and `prepare_seed_worktree` both operate on the single
    shared clone under `reference-cache`. Without serialisation, concurrent cells
    contend on `index.lock` and the losers die before training starts -- which is
    exactly what happened on 2026-08-23, killing two of three historical cells in
    the same second. See `DEFECT_2026-08-23_REFERENCE_SETUP_HAS_NO_LOCK.md`.

    A lock that does not actually exclude is worse than no lock, because it
    retires the vigilance that would otherwise stagger the launches. So this
    tests exclusion by observation, not by inspecting the code.
    """

    def test_two_holders_never_overlap(self) -> None:
        """Run two threads through the lock and check the critical sections are
        disjoint in time. A no-op lock interleaves them and fails this."""
        import threading
        import time

        from scripts.shd_calibration.runner import reference_checkout_lock

        intervals: list[tuple[float, float]] = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(2)

        def hold() -> None:
            try:
                barrier.wait(timeout=10)
                with reference_checkout_lock():
                    entered = time.monotonic()
                    # Long enough that an unsynchronised pair reliably overlaps.
                    time.sleep(0.25)
                    intervals.append((entered, time.monotonic()))
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

        threads = [threading.Thread(target=hold) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        self.assertEqual(errors, [], f"a holder raised: {errors}")
        self.assertEqual(len(intervals), 2, "both holders must have run")
        first, second = sorted(intervals)
        self.assertLessEqual(
            first[1],
            second[0] + 1e-6,
            "the two critical sections overlapped, so the lock does not exclude",
        )

    # There was a `test_the_lock_is_released_when_the_body_raises` here. It
    # could not fail: CPython refcounting closes the file handle as soon as it
    # leaves scope, and closing an fd releases its flock, so the lock is
    # released whether or not the `finally` block runs. The test passed against
    # a deliberately leaking implementation -- verified by mutation -- which
    # makes it exactly the kind of check this workspace keeps finding and
    # deleting. It is gone rather than left green.
    #
    # The `finally` in `reference_checkout_lock` stays. It is defensive, not
    # load-bearing, and it costs nothing.


def _is_spikingjelly(name: str) -> bool:
    return name == "spikingjelly" or name.startswith("spikingjelly.")


@contextlib.contextmanager
def only_this_spikingjelly(tmp: str):
    """`tmp` is the only place `spikingjelly` can come from inside the block.

    A real spikingjelly already imported (or cached by an earlier test) would
    satisfy an import and hide a fake, so every spikingjelly module is set aside
    first. On exit whatever the block imported is dropped and the set-aside
    modules are put back, even when the block itself removed `tmp` from
    sys.path.
    """
    cached = {name: sys.modules.pop(name) for name in list(sys.modules)
              if _is_spikingjelly(name)}
    sys.path.insert(0, tmp)
    try:
        yield
    finally:
        # Modules first, and the path entry only if the block left it there.
        for name in [n for n in sys.modules if _is_spikingjelly(n)]:
            del sys.modules[name]
        sys.modules.update(cached)
        if tmp in sys.path:
            sys.path.remove(tmp)


class ReferenceKernelInvariantTests(unittest.TestCase):
    """The two structural claims the ablation series rests on and no run can test.

    `RESULT_2026-08-24_EVERY_CONFIGURABLE_DIFFERENCE_IS_MEASURED.md` concludes
    that the residual gap lives in the reference's 25-tap temporal kernel, on the
    strength of two claims read out of the pinned upstream source:

      1. the kernel is constructed in **every** `model_type`, so no configuration
         removes it -- which is why the "delay-free" ablation still had it, and
         why the conclusion is supported by elimination rather than measurement;
      2. `time_step` cannot be varied on its own, because it also sets
         `max_delay = 250 // time_step` and therefore the kernel width -- which is
         why the binning difference was never ablated.

    Both were prose. If upstream ever gains a genuine no-kernel mode, or decouples
    the kernel from `time_step`, those claims become false and the conclusion
    needs revisiting -- silently, because nothing would notice. These tests
    notice.
    """

    #: The pinned upstream config, before `prepare_seed_worktree` rewrites it.
    PINNED_CONFIG = (
        "results/shd_instrument_v4/reference-cache/SNN-delays/best_config_SHD.py"
    )
    PINNED_MODEL = (
        "results/shd_instrument_v4/reference-cache/SNN-delays/snn_delays.py"
    )
    #: The modules the pinned config may lack outside `.venv-shd-cal`.
    REFERENCE_DEPS = ("spikingjelly", "torch")
    #: Every mode `config.py` documents on its `model_type` line.
    MODEL_TYPES = ("snn_delays", "snn_delays_lr0", "snn")

    def pinned(self, relative: str) -> pathlib.Path:
        path = ROOT / relative
        if not path.is_file():
            self.skipTest(
                f"pinned upstream checkout absent ({relative}); it is gitignored "
                "and created on demand by `setup-reference`. Run a reference cell "
                "to materialise it -- these invariants are unverified until then."
            )
        return path

    def config_with(self, **overrides: object):
        """Exec the pinned config with class attributes overridden."""
        source = self.pinned(self.PINNED_CONFIG).read_text()
        for key, value in overrides.items():
            pattern = rf"^(\s*){key}\s*=\s*[^\n#]+"
            # Count the substitutions rather than comparing text: overriding a
            # key with the value it already holds is a legitimate no-op that
            # leaves the source identical, and an earlier version of this guard
            # mistook that for a failed match.
            source, count = re.subn(
                pattern, rf"\g<1>{key} = {value!r}", source, count=1, flags=re.M
            )
            self.assertEqual(
                count, 1, f"could not override {key}; the config's shape changed"
            )
        namespace: dict = {}
        try:
            exec(compile(source, "pinned_config", "exec"), namespace)  # noqa: S102
        except ModuleNotFoundError as e:
            # The pinned config imports `spikingjelly` (which needs torch) at
            # module level, and only the calibration env carries them. Any
            # other missing module is a defect and propagates. Only an absent
            # TOP-LEVEL package excuses: `spikingjelly.activation_based` missing
            # from an installed spikingjelly is a wrong version, not an absence.
            if e.name not in self.REFERENCE_DEPS:
                raise
            self.skipTest(
                f"pinned config needs `{e.name}`, which this interpreter lacks; "
                "the calibration setup installs it into `.venv-shd-cal` -- these "
                "invariants are unverified until then."
            )
        return namespace["Config"]

    def test_only_a_missing_reference_dependency_is_a_skip(self) -> None:
        """A config whose import is broken for any other reason must fail, not
        skip: a renamed or typo'd module is a defect, not a missing env."""
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "best_config_SHD.py"
            broken.write_text("import binn_no_such_module_xyz\nclass Config: pass\n")
            probe = ReferenceKernelInvariantTests("test_the_kernel_construction_is_not_guarded_by_model_type")
            probe.pinned = lambda relative: broken
            try:
                with self.assertRaises(ModuleNotFoundError):
                    probe.config_with()
            except unittest.SkipTest as skip:
                self.fail(f"skipped on a module that is not a reference dependency: {skip}")

    def test_an_installed_reference_dependency_missing_a_submodule_is_a_failure(self) -> None:
        """`spikingjelly` present but without `activation_based` (a wrong
        version) is a broken environment, not an absent one: it must fail."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "spikingjelly").mkdir()
            (Path(tmp) / "spikingjelly" / "__init__.py").write_text("")
            broken = Path(tmp) / "best_config_SHD.py"
            broken.write_text(
                "from spikingjelly.activation_based import neuron\nclass Config: pass\n"
            )
            probe = ReferenceKernelInvariantTests("test_the_kernel_construction_is_not_guarded_by_model_type")
            probe.pinned = lambda relative: broken
            with only_this_spikingjelly(tmp):
                try:
                    with self.assertRaises(ModuleNotFoundError):
                        probe.config_with()
                except unittest.SkipTest as skip:
                    self.fail(f"skipped on an installed package's missing submodule: {skip}")

    def test_the_probe_restores_modules_even_if_the_config_removed_its_path_entry(self) -> None:
        """A pinned config is arbitrary code: one that edits sys.path must not
        stop the cached spikingjelly from being put back."""
        import types
        cached = types.ModuleType("spikingjelly")
        cached.__path__ = []
        before = {n: m for n, m in sys.modules.items() if _is_spikingjelly(n)}
        sys.modules["spikingjelly"] = cached
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with only_this_spikingjelly(tmp):
                    exec(compile(f"import sys\nsys.path[:] = [p for p in sys.path if p != {tmp!r}]\n",
                                 "pinned_config", "exec"), {})
                    self.assertNotIn(tmp, sys.path)
            self.assertIs(sys.modules.get("spikingjelly"), cached)
        finally:
            for name in [n for n in sys.modules if _is_spikingjelly(n)]:
                del sys.modules[name]
            sys.modules.update(before)

    def test_the_probe_drops_what_it_imported_when_nothing_was_cached(self) -> None:
        """With no spikingjelly cached there is nothing to restore, so the only
        thing keeping a fake one from leaking into later tests is the delete."""
        before = {n: m for n, m in sys.modules.items() if _is_spikingjelly(n)}
        for name in before:
            del sys.modules[name]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "spikingjelly").mkdir()
                (Path(tmp) / "spikingjelly" / "__init__.py").write_text("")
                (Path(tmp) / "spikingjelly" / "sub.py").write_text("")
                with only_this_spikingjelly(tmp):
                    import spikingjelly.sub  # noqa: F401
                    self.assertIn("spikingjelly.sub", sys.modules)
            self.assertNotIn("spikingjelly", sys.modules)
            self.assertEqual([n for n in sys.modules if _is_spikingjelly(n)], [])
            self.assertNotIn(tmp, sys.path)
        finally:
            for name in [n for n in sys.modules if _is_spikingjelly(n)]:
                del sys.modules[name]
            sys.modules.update(before)

    def test_the_submodule_probe_holds_with_a_real_spikingjelly_already_imported(self) -> None:
        """The probe above must not depend on test order: with a complete
        spikingjelly cached first, it still sees only its broken fake, and the
        cached modules are restored afterwards."""
        import types
        complete = types.ModuleType("spikingjelly")
        complete.__path__ = []
        sub = types.ModuleType("spikingjelly.activation_based")
        sub.neuron = object()
        complete.activation_based = sub
        before = {n: m for n, m in sys.modules.items()
                  if n == "spikingjelly" or n.startswith("spikingjelly.")}
        sys.modules["spikingjelly"] = complete
        sys.modules["spikingjelly.activation_based"] = sub
        try:
            result = unittest.TestResult()
            ReferenceKernelInvariantTests(
                "test_an_installed_reference_dependency_missing_a_submodule_is_a_failure"
            ).run(result)
            self.assertEqual((result.failures, result.errors, result.skipped), ([], [], []))
            self.assertIs(sys.modules.get("spikingjelly"), complete)
            self.assertIs(sys.modules.get("spikingjelly.activation_based"), sub)
        finally:
            for name in [n for n in sys.modules
                         if n == "spikingjelly" or n.startswith("spikingjelly.")]:
                del sys.modules[name]
            sys.modules.update(before)

    def test_the_temporal_kernel_survives_every_model_type(self) -> None:
        """No documented mode removes the kernel."""
        widths = {}
        for model_type in self.MODEL_TYPES:
            config = self.config_with(model_type=model_type)
            widths[model_type] = config.max_delay
            self.assertGreaterEqual(
                config.max_delay,
                2,
                f"model_type={model_type!r} gives max_delay={config.max_delay}, "
                "which would be a genuine no-kernel mode. If upstream added one, "
                "the delay-free ablation can finally be run properly and "
                "RESULT_2026-08-24_EVERY_CONFIGURABLE_DIFFERENCE_IS_MEASURED.md "
                "section 4 must be revisited.",
            )
        self.assertEqual(
            len(set(widths.values())),
            1,
            f"model_type changes the kernel width ({widths}); the ablation varied "
            "more than it claimed",
        )

    def test_the_kernel_construction_is_not_guarded_by_model_type(self) -> None:
        """Reading the config is not enough: the *model* must build it
        unconditionally too. Three `Dcls1d(` constructions, none behind a
        `model_type` branch."""
        source = self.pinned(self.PINNED_MODEL).read_text()
        lines = source.splitlines()
        constructions = [i for i, line in enumerate(lines) if "Dcls1d(" in line]
        self.assertGreaterEqual(
            len(constructions), 3, "expected the input, hidden and output kernels"
        )
        for index in constructions:
            window = "\n".join(lines[max(0, index - 6):index + 1])
            self.assertNotIn(
                "model_type",
                window,
                f"the Dcls1d at line {index + 1} sits under a model_type branch; "
                "a mode that skips the kernel may now exist",
            )

    def test_time_step_cannot_be_varied_without_moving_the_kernel(self) -> None:
        """The reason the binning difference was never ablated."""
        observed = {}
        for time_step in (2, 5, 10):
            config = self.config_with(time_step=time_step)
            observed[time_step] = config.max_delay
        self.assertEqual(
            len(set(observed.values())),
            len(observed),
            f"max_delay no longer tracks time_step ({observed}); if they have been "
            "decoupled, the binning ablation is now a clean single variable and "
            "should be run",
        )
        # Pin the shipped point too, so a change to the 250 ms span is caught.
        self.assertEqual(
            observed[10], 25, f"the shipped kernel width moved: {observed}"
        )


class AttentionMirrorTests(unittest.TestCase):
    def test_arms_selftest_passes(self) -> None:
        from scripts.shd_calibration import arms

        self.assertTrue(arms.selftest(verbose=False))

    def test_shdwgt3_roundtrip_and_shdwgt4_rejected(self) -> None:
        from scripts.shd_calibration import arms
        from scripts.shd_calibration.model import Weights

        rng = np.random.default_rng(123)
        base = Weights(
            rng.standard_normal((8, 12)).astype(np.float32),
            rng.standard_normal((20, 8)).astype(np.float32),
            rng.standard_normal(20).astype(np.float32),
        )
        attn = arms._make_test_attention(rng, hidden=8, n_classes=20, d_model=32, layers=4)
        arm = arms.Arm.from_label("ff+fixed+attn")
        weights = arms.ArmWeights(base=base, attn=attn)
        with tempfile.TemporaryDirectory() as td:
            v3_path = Path(td) / "attn.weights"
            arms.save_arm_weights(v3_path, weights, arm)
            loaded, loaded_arm = arms.load_arm_weights(v3_path)
            self.assertEqual(loaded_arm, arm)
            self.assertTrue(np.array_equal(loaded.base.w_in, weights.base.w_in))
            self.assertIsNotNone(loaded.attn)
            assert loaded.attn is not None
            self.assertEqual((loaded.attn.d_model, loaded.attn.layers), (32, 4))
            for expected, observed in zip(attn.arrays(), loaded.attn.arrays(), strict=True):
                self.assertTrue(np.array_equal(expected, observed))

            v4_path = Path(td) / "v4.weights"
            v4_path.write_bytes(arms.WEIGHT_MAGIC_V4 + b"\x00" * 64)
            with self.assertRaisesRegex(ValueError, "SHDWGT4"):
                arms.load_arm_weights(v4_path)

    def test_ff_fixed_attn_nonzero_wo_parity_against_rust(self) -> None:
        import subprocess
        from scripts.shd_calibration import arms
        from scripts.shd_calibration.runner import _compare_parity_payloads

        if not RUST_BINARY.is_file():
            self.skipTest(f"release binary not built: {RUST_BINARY}")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fixture_path = td_path / "events.events"
            write_fixture_cache(fixture_path)
            weights_path = td_path / "nonzero-wo.weights"
            orders_path = td_path / "orders.bin"
            rust_out = td_path / "rust-parity.json"
            subprocess.run(
                [
                    str(RUST_BINARY),
                    "init",
                    "--n-inputs",
                    "700",
                    "--hidden",
                    "4",
                    "--classes",
                    "20",
                    "--seed",
                    "91",
                    "--epochs",
                    "1",
                    "--n-train",
                    "20",
                    "--arm",
                    "ff+fixed+attn",
                    "--attn-dim",
                    "32",
                    "--attn-layers",
                    "4",
                    "--weights",
                    str(weights_path),
                    "--orders",
                    str(orders_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            # Populate non-zero W_o so all 4 attention blocks' Q/K/V/O paths are active.
            weights, arm = arms.load_arm_weights(weights_path)
            assert weights.attn is not None
            rng = np.random.default_rng(77)
            for block in weights.attn.blocks:
                block.w_o[:] = (rng.standard_normal(block.w_o.shape) * 0.15).astype(np.float32)
            arms.save_arm_weights(weights_path, weights, arm)

            sample = frame_events(
                read_event_cache(fixture_path)[3],
                Contract("published", 10),
                "channels-700",
            )
            python_payload = arms.parity_payload_arm(weights_path, sample)
            subprocess.run(
                [
                    str(RUST_BINARY),
                    "parity",
                    "--events",
                    str(fixture_path),
                    "--index",
                    "3",
                    "--contract",
                    "published-10ms",
                    "--geometry",
                    "channels-700",
                    "--arm",
                    "ff+fixed+attn",
                    "--weights",
                    str(weights_path),
                    "--out",
                    str(rust_out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            rust_payload = json.loads(rust_out.read_text())
            report = _compare_parity_payloads(python_payload, rust_payload)
            self.assertTrue(report["frame_hash_match"])
            self.assertTrue(report["forward_parity"], f"forward parity failed: {report}")
            self.assertTrue(report["gradient_parity"], f"gradient parity failed: {report}")
            self.assertTrue(report["update_parity"], f"update parity failed: {report}")

    def test_train_cell_arm_matches_rust_on_fixture(self) -> None:
        import subprocess
        from scripts.shd_calibration import arms

        if not RUST_BINARY.is_file():
            self.skipTest(f"release binary not built: {RUST_BINARY}")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fixture_path = td_path / "events.events"
            write_fixture_cache(fixture_path)
            weights_path = td_path / "init.weights"
            orders_path = td_path / "init.orders"
            py_out = td_path / "py.json"
            rs_out = td_path / "rs.json"
            subprocess.run(
                [
                    str(RUST_BINARY),
                    "init",
                    "--n-inputs",
                    "140",
                    "--hidden",
                    "8",
                    "--classes",
                    "20",
                    "--seed",
                    "5170001",
                    "--epochs",
                    "2",
                    "--n-train",
                    "20",
                    "--arm",
                    "ff+fixed+attn",
                    "--attn-dim",
                    "8",
                    "--attn-layers",
                    "2",
                    "--weights",
                    str(weights_path),
                    "--orders",
                    str(orders_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            py_payload = arms.train_cell_arm(
                fixture_path,
                fixture_path,
                Contract("published", 10),
                "adjacent-sum-5",
                weights_path,
                orders_path,
                epochs=2,
                output=py_out,
            )
            subprocess.run(
                [
                    str(RUST_BINARY),
                    "train-cell",
                    "--train-events",
                    str(fixture_path),
                    "--test-events",
                    str(fixture_path),
                    "--contract",
                    "published-10ms",
                    "--geometry",
                    "adjacent-sum-5",
                    "--arm",
                    "ff+fixed+attn",
                    "--weights",
                    str(weights_path),
                    "--orders",
                    str(orders_path),
                    "--epochs",
                    "2",
                    "--out",
                    str(rs_out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            rs_payload = json.loads(rs_out.read_text())
            self.assertEqual(py_payload["accuracy"], rs_payload["accuracy"])
            self.assertAlmostEqual(
                float(py_payload["mean_loss"]), float(rs_payload["mean_loss"]), places=5
            )
            self.assertAlmostEqual(
                float(py_payload["mean_gradient_norm"]),
                float(rs_payload["mean_gradient_norm"]),
                places=4,
            )
            self.assertAlmostEqual(
                float(py_payload["mean_update_rms"]),
                float(rs_payload["mean_update_rms"]),
                places=5,
            )

    def test_matrix_verdict_calibrated_on_amended_attention_cells(self) -> None:
        def make_rows(py_accs: tuple[float, float, float], rs_accs: tuple[float, float, float], status: str = "CELL_PASS"):
            rows: list[dict[str, object]] = []
            for seed, py_acc, rs_acc in zip(SEEDS, py_accs, rs_accs, strict=True):
                for backend, acc in (("python", py_acc), ("rust", rs_acc)):
                    rows.append(
                        {
                            "contract": "published-2ms",
                            "geometry": "adjacent-sum-5",
                            "hidden": 128,
                            "epochs": 400,
                            "seed": seed,
                            "backend": backend,
                            "arm": "ff+fixed+attn",
                            "attn_dim": 32,
                            "attn_layers": 4,
                            "result": {
                                "accuracy": acc,
                                "scientific_status": status,
                            },
                        }
                    )
            return rows

        passing = make_rows((0.831, 0.828, 0.835), (0.832, 0.829, 0.834))
        self.assertEqual(matrix_verdict(passing), "CALIBRATED")

        gap_too_wide = make_rows((0.801, 0.828, 0.835), (0.860, 0.829, 0.834))
        self.assertEqual(matrix_verdict(gap_too_wide), "FAIL")

        cell_failed = make_rows((0.831, 0.828, 0.835), (0.832, 0.829, 0.834), status="CELL_FAIL")
        self.assertEqual(matrix_verdict(cell_failed), "FAIL")


if __name__ == "__main__":
    unittest.main()
