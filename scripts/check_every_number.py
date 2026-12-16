#!/usr/bin/env python3
"""Every four-decimal number in a campaign-wave result must come from the cells.

# Why this is stronger than `verify_published_numbers.py`

That script checks a **curated list**: someone decided which numbers matter and
wrote a regex for each. It cannot catch a number nobody thought to list. This one
inverts the question — it takes *every* number in the document and asks whether
the cells can produce it — so the default is suspicion rather than trust.

It found one on its first run. Wave 9's residual gain under shuffling was
published as **+0.0049**, which is `0.6983 − 0.6934`: the difference of the two
already-rounded means printed above it in the same table. From the cells the
difference is 0.004969, which is **+0.0050**. One part in ten thousand, no
consequence for the conclusion, and exactly the class of error a curated list
does not look for because nobody would think to curate it.

# What counts as "from the cells"

Means, per-seed values, minima and maxima over any recorded configuration; and
between any two configurations, the pooled difference of means, the paired
per-seed difference, its extremes, and the ratio of their means. Headroom
(`1 − mean`) is included because the paper reports it.

Numbers that legitimately come from elsewhere are listed in `ELSEWHERE`, each
with the corpus it came from. A stale entry fails, so the list cannot rot into a
way of silencing the check.

    python3 scripts/check_every_number.py
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from campaign_plan_loader import discover_corpus_plans, validate_cell  # noqa: E402
from cell_validity import validity_problems  # noqa: E402,F401

#: Campaign directories whose cells are the evidence for the documents below.
CORPORA = [
    ROOT / "results/shd_attention_campaign_v1/cells",
    ROOT / "results/shd_attention_campaign_v2",
    # The Azure cells landed on 2026-08-25 and were, until then, the only
    # campaign cells on disk with no document in this sweep and no corpus here
    # — so the one result written from them was the one set of numbers nothing
    # recomputed. Its own write-up said the figures had been "re-derived from
    # those files"; by hand, once, by the person who wrote them down.
    ROOT / "results/azure-d32l4-scope-v1/results",
    # Waves 26-28 landed in a THIRD corpus directory and this list was last
    # edited at wave 25, so all 612 of their cells sat outside the sweep while
    # it went on reporting a count. The symptom was thirteen numbers in three
    # wave results declared underivable -- correctly, because the cells that
    # produce them were not being read. The floor below is what makes the same
    # omission fail loudly the next time a corpus is added.
    ROOT / "results/shd_attention_campaign_v3",
    # Wave 29 landed in a FOURTH directory, and for the same reason as the note
    # above it had to be added here or its numbers would be checked against
    # cells that are not its own. That is not hypothetical: with this line
    # absent, five of the six numbers in the wave-29 result matched anyway --
    # 0.7068, 0.5956, 0.7615, 0.1112 and 0.0467 were all credited to FLEET
    # cells, while zero wave-29 configurations were loaded. Only 0.8261 failed
    # to collide, and it is the only reason the omission was noticed at all.
    ROOT / "results/shd_attention_wave29_local",
]

#: The platform each wave's cells were produced on; absent means the campaign's
#: glibc fleet, which is every wave but one.
#:
#: `operating_point` below deliberately drops the wave label so that a wave can
#: be compared against a control an earlier wave recorded -- the campaign's
#: whole reuse design. That is correct until two waves are not the same
#: computer. Wave 29 ran on Apple libm, where `exp`, `ln`, `tanh` and `powf`
#: are not bit-identical to glibc's
#: (`FINDING_2026-08-19_LIBM_PORTABILITY_OF_REPLAY.md`). Pairing a wave-29 arm
#: against a fleet arm would manufacture a "gain" that is partly a libm
#: difference, and this sweep would then offer it as a value the cells produce.
#:
#: `AMENDMENT_2026-09-07_WAVE_29_RUNS_ON_THE_LOCAL_PLATFORM.md` section 8 named
#: this hazard -- "a future analyser that pools across waves would silently mix
#: two platforms in one mean" -- before the wave ran. This is that analyser.
FLEET = "aarch64-unknown-linux-gnu"
WAVE_PLATFORM = {"w29asy": "aarch64-apple-darwin"}

#: Cells the sweep must find before it may report on anything. A corpus path
#: that stops matching -- renamed, moved, or a directory nobody added -- reads
#: as an empty glob, and an empty glob makes every number resting on it
#: "underivable" rather than making the sweep say it lost its evidence. That is
#: the difference between a wrong number and an unread corpus, and this script
#: reported the second as the first for three waves.
#:
#: 3,934 cells load today across five corpora. The floor is set so that losing
#: ANY corpus trips it, including the smallest: wave 29 is 48 cells, and
#: 3,934 - 48 = 3,886 < 3,900. `len(groups) < 50` above cannot do this job --
#: v2 alone carries hundreds of configurations, so four of the five corpora can
#: vanish beneath it.
#:
#: Raised 3,800 -> 3,900 on 2026-09-09 when wave 29 landed and became the
#: smallest corpus by a wide margin; at 3,800 it could have gone missing in
#: silence. `test_the_cell_floor_fires_when_a_corpus_goes_missing` is what
#: forces this number up every time a corpus is added, rather than leaving it
#: to whoever remembers.
MIN_CELLS = 3900

#: The wave results. Each rests on the cell corpora above and nothing else.
# Wave results, by wave number rather than by date. The pattern was
# `RESULT_2026-08-2[0-3]_W*.md` — a four-day window that closed on 2026-08-24,
# so every wave written afterwards fell silently outside it while the script
# went on printing "every number in every wave result follows from the cells".
# The old `if not DOCUMENTS` guard could never fire, because the twelve
# documents inside the window match forever. `_W[0-9]` rather than `_W`,
# because `_WITHDRAWN` and `_WITH_HEADROOM` are not waves.
DOCUMENTS = sorted(
    set((ROOT / "results").glob("RESULT_*_W[0-9]*.md"))
    # Not a wave, and so outside the glob: the Azure campaign is `az8*`. It is
    # named rather than pattern-matched because there is one of it.
    | {ROOT / "results/RESULT_2026-08-22_AZURE_TRUNCATED_AT_95_OF_252.md"}
)
#: The manuscript. It was deliberately NOT swept until 2026-08-27, on the ground
#: that it draws on corpora this script does not load -- the hybrid lab, the
#: instrument calibration, and published literature -- so a cell-only sweep would
#: report 47 of its 119 numbers as unexplained when they are simply sourced
#: elsewhere. That was true and it was also the largest hole in the record: the
#: one artefact anyone outside this repository will read was the one artefact no
#: mechanical check touched. The note that replaced the check said the 47 had
#: been "traced on 2026-08-27" and each found in another document — by hand,
#: once, with the result written in prose and never re-run.
#:
#: The sweep below closes it at three NAMED tiers, and the tiers are printed
#: separately because they are not the same evidence:
#:
#:   A  derived from the cells, exactly as a wave result is
#:   B  named in ELSEWHERE, with the derivation stated there
#:   C  traced to one named primary record that still contains it
#:
#: Tier C is weaker than tier A and must never be reported as though it were.
#: What it establishes is that the value exists in a specific machine-written run
#: record, that the record still exists, and that it still carries the value —
#: so a paper number cannot drift from its source, and a source cannot be
#: deleted, without this failing. What it does NOT establish is that every
#: occurrence of that value in the paper refers to that record: the table is
#: keyed by value, and `0.5000` occurs eight times in the manuscript meaning
#: chance, an EventProp FAIL, and a broadcast arm.
PAPER = ROOT / "results/PAPER_DRAFT.md"

#: Documents that may not be cited as a source for a paper number, because they
#: are the paper's own downstream artefacts. Tracing `PAPER_DRAFT.md` to
#: `PAPER_RESULTS_TABLE.md` is not provenance; it is the same claim written
#: twice. Every entry in `PAPER_SOURCES` is checked against this list, so the
#: table cannot quietly acquire a circular citation.
PAPER_SIDE = frozenset({
    "PAPER_DRAFT.md", "PAPER_RESULTS_TABLE.md", "PAPER_SKELETON.md",
    "PAPER_METRICS_FULL.md", "PAPER_FIGURE_SPEC.md", "PAPER_VERIFY.md",
    "PAPER_STATUS_2026-08-20.md", "PUBLISHABLE_CLAIMS.md",
    "VENUE_FORMATTING.md", "INDEX.md",
})

#: A count that must not silently shrink. Both floors below are enforced in
#: `main`; `MIN_DOCUMENTS` was declared here on 2026-08-24 and never read, so a
#: narrowed glob would have swept fewer documents and still reported success —
#: the exact failure the constant was written to prevent.
MIN_DOCUMENTS = 14
MIN_PAPER_NUMBERS = 110

#: Values with a named source that a generator ALSO reaches, each with the
#: judgement a human made. A new overlap fails; a declared one is reported and
#: passes; a declaration whose overlap has gone fails as stale.
#:
#: Every entry here is a coincidence rather than a derivation, which is what a
#: 22%-dense `paired` generator predicts. An overlap that is NOT a coincidence
#: means the named entry has become unnecessary and should be deleted instead —
#: that happened to `0.9995` on 2026-08-28, a ratio across budgets the enlarged
#: corpus genuinely produces.
KNOWN_COINCIDENCE = {
    "0.9390": "a published 25-tap temporal-convolutional SHD result from "
              "another paper. No cell of this campaign can produce it, so the "
              "match is arithmetic and nothing else.",
    "0.6775": "a July C1 / Gate G2 local mean from the matched-architecture "
              "program, which does not run on the SHD instrument at all.",
    "0.2370": "a July C1 gap lower bound, same program, same reasoning.",
    # Surfaced on 2026-09-02 when wave 24's 336 cells took the `paired`
    # generator from 3,080 quantities to 4,125 — from a 24.9% chance of matching
    # a random 4dp value to 30.9%. All three are from the matched-architecture
    # program, whose named source documents mention SHD nowhere: different task,
    # different corpus, different arms, and no cell of this campaign can produce
    # them. Same class and same judgement as `0.6775`, `0.2370` and `0.8267`.
    #
    # `0.0192` is the clearest of the three, because it has flickered: at 393
    # cells it was flagged, at 504 it was not, and at 1,773 it is again. A value
    # that appears and disappears as unrelated cells land is not being derived
    # by anything.
    # Surfaced on 2026-09-29, when the abstract began quoting the anchor DiD
    # itself instead of misreporting the attention arm's own shuffle cost
    # (0.1347) as the collapse of the advantage. The statistic is recomputed
    # from the four-arm seed intersection by `w21_point` in
    # verify_published_numbers.py; the `paired` generator only reaches it by
    # arithmetic accident.
    # 2026-09-29: six declarations of this class (0.0767, 0.0862, 0.0893,
    # 0.0959, 0.0968, 0.1881) were deleted the same day, when the rewritten
    # section 3.5 stopped quoting them; the judgement they recorded stands for
    # this one.
    "0.1205": "W21's seed-paired DiD at the h128 anchor, n=32: a difference "
              "OF paired differences, which this sweep generates no "
              "second-order quantity for; recomputed by name in "
              "verify_published_numbers.py.",
    "0.1881": "W21's seed-paired DiD at h768/d32L4: the same class as 0.1205, "
              "back in the draft on 2026-09-29 where §3.5 names h768 as the "
              "point carrying the failed Spearman prediction.",
    "0.1429": "H21-3's Spearman rho, exactly -1/7: a rank statistic over six "
              "widths, which no cell generator produces; the `paired` "
              "generator reaches the digits by accident.",
    "0.9972": "the mean `temporal_audit.relocated_fraction` over wave 24's 48 "
              "`bin-shuffled` cells. This sweep generates quantities from "
              "`accuracy` alone, so no generator computes a relocated fraction "
              "however dense it gets; its ELSEWHERE entry names the record.",
    "0.0192": "the recurrent gap lower confidence bound (−0.0192) of the matched "
              "dense-LIF C1 program, from "
              "`results/matched_rerun_2026-08-25/c1_match_recurrent.md`. That "
              "program does not run on the SHD instrument at all.",
    # Surfaced on 2026-09-07 when waves 26-28's 612 cells were added to CORPORA
    # -- the corpus that had been sitting unread while thirteen of their own
    # numbers were reported as underivable. Checked rather than assumed: with
    # the v3 corpus removed, `explain` returns None for all seven, so not one of
    # them was reachable by any generator before those cells landed. That is the
    # flicker `0.0192` is declared on, seven times over.
    #
    # Six name a source in the C1 / matched-architecture / Track B program.
    # Grepped: not one of those six documents contains the string "SHD". They
    # are a different task, a different substrate and a different harness, and
    # no cell of this campaign computes anything they report.
    "0.1380": "the structured-feedback continual-learning gap lower bound "
              "(z=1.960, n=20) from `results/c1_sfb_cont.md`.",
    "0.2601": "the live-DFA gap lower bound (z=1.960, n=20) from "
              "`results/c1_dfa_live.md`. Same program, same reasoning.",
    "0.7262": "the mean local-assembly accuracy of structured-B from "
              "`results/c1_sfb.md` (0.7262 +- 0.059176).",
    "0.9925": "the matched-architecture graded-error x DFA arm's dense "
              "reference accuracy, from "
              "`results/matched_rerun_2026-08-25/c1_matched-dfa_feedforward.md`.",
    "0.9950": "the matched-architecture REINFORCE x DFA-feedback arm's dense "
              "reference accuracy, from the rerun beside it. Same program.",
    "0.9988": "the gap-closed figure of Track B v130 E1.3, from a result this "
              "repository WITHDREW on 2026-08-19. A withdrawn number is still a "
              "published one and still has to be traceable; that it is now also "
              "reachable by an SHD cell pair is arithmetic.",
    # Already carried in ELSEWHERE as a second-order gain difference. It now
    # additionally collides with a `pooled` value, so it needs both: the
    # ELSEWHERE entry says what it is, this says the generator does not derive
    # it. `0.9972` is carried in both for the same reason.
    "0.2145": "H23-2, gain(e100) - gain(e400) at h1024/d32L4, declared in "
              "ELSEWHERE as second order. The `pooled` collision arrived with "
              "the v3 cells and is not a derivation of a difference of gains.",
    "0.6825": "the local accuracy of structured-B on a capacity substrate, from "
              "`results/c1_sfb_cap.md` — the same program, the same reasoning.",
    "0.9875": "the graded-DFA gap LCB, from "
              "`results/matched_rerun_2026-08-25/c1_matched-dfa_recurrent.md`. "
              "It is quoted twice in the manuscript and neither occurrence is an "
              "SHD quantity.",
    "0.8267": "xor_thresh under DFA — a two-class XOR fixture in the "
              "matched-architecture program, which shares no task, no corpus "
              "and no arm with the SHD instrument. It collided with a per-seed "
              "accuracy the moment wave 20 landed, in `arm`, the sparsest "
              "generator at 6.8%.",
    "0.1411": "M-2, a difference OF gains. This sweep deliberately generates no "
              "second-order quantities, so a `pooled` match cannot be the same "
              "computation.",
    "0.0453": "C-2, gain(t500) − gain(t100): a difference OF gains across the "
              "resolution ladder, second order, and recomputed by name in "
              "verify_published_numbers.py.",
    "0.0116": "H16-1's h384 − h512 gap, the negative one that breaks the chain. "
              "A difference OF gains, judged exactly as 0.0453 is.",
    "0.0737": "the live opt-in REINFORCE gap LCB from "
              "`results/CAMPAIGN_2026-07-23_CLAIM_FREEZE.md` — the "
              "matched-architecture program, not the SHD instrument.",
    "0.9700": "an A6 ceiling-health reference accuracy "
              "(`results/a6_ceiling_health_2026-08-19/a6_report.md`); that "
              "program measures a dense-LIF gradient reference on a two-class "
              "fixture and shares no cell with this campaign.",
    # `0.8200` and `0.9863` were declared here earlier on 2026-09-03 and removed
    # the same day: wave 25's last 353 cells landed between the declaration and
    # the next sweep, and the collisions they recorded went away. A declaration
    # whose overlap has gone FAILS as stale, which is the property that stops
    # this list rotting into a way of silencing the check -- and it is the same
    # instability that makes `0.0192` the clearest coincidence in the file.
    # Declare against a corpus that has stopped moving.
    # Also 2026-09-03. `paired` is now 4,806 quantities (35.6% chance of matching
    # a random 4dp value) and `arm` 1,074 (10.5%), against 3,080 and 24.9% when
    # wave 21's DiDs were first judged. Every entry below is one of the two
    # established classes: a second-order quantity this sweep does not generate,
    # or a value from a program that does not run on the SHD instrument.
    "0.1119": "W22's seed-paired DiD at h128 / `fixed-t250`. A difference OF "
              "paired differences; this sweep generates no second-order "
              "quantity, so a `paired` match is not the same computation.",
    # 2026-09-03, after wave 25's 353rd cell landed and the corpus stopped
    # moving. Exactly one construction in the whole `paired` set reaches this
    # value: the mean delta between wave 2's h128/`d128l1` intact arm and wave
    # 25's h128/`d64l4` bin-shuffled arm, 0.11612927 over their shared seeds.
    # Those two are "comparable" only because `operating_point` strips the
    # attention shape, so the pair spans two waves AND two shapes and is a
    # comparison no document in this campaign makes.
    "0.1161": "W22's seed-paired DiD at h128 / `fixed-t500` / d32L4, the finest "
              "rung of H22-4, quoted again as H25-2's `fixed-t500` order term. "
              "A difference OF paired differences, which this sweep does not "
              "generate; the single colliding first-order construction pairs "
              "wave 2 against wave 25 across two attention shapes.",
    "0.3111": "K, the kernel's worth: mean(Arm A) − mean(Arm B) over six "
              "PyTorch runs of the pinned reference. Neither mean is a cell of "
              "this campaign and their difference is second order besides.",
    "0.5025": "v21 Soft-WTA × structured B at chance, from "
              "`results/c1_sfb_soft.md` — the matched-architecture program, "
              "which shares no task, corpus or arm with the SHD instrument.",
    "0.9100": "a matched RL recurrent local accuracy from "
              "`results/matched_rerun_2026-08-25/c1_matched-rl_recurrent.md`; "
              "same program, same reasoning.",
    # Surfaced on 2026-09-03 when wave 25's cells pushed the `paired` generator
    # further still. Both are membrane-ablation values: six PyTorch runs of the
    # pinned third-party reference, a corpus this sweep does not generate from
    # at all, so a collision with a cell-derived difference is arithmetic and
    # nothing else. Their ELSEWHERE entries name the record that establishes
    # them and stay.
    "0.1067": "the reference's lead over the instrument in the membrane series "
              "(0.9387 − 0.8320). A difference of two means from the ablation "
              "corpus, one of which is not a cell of this campaign.",
    # Wave 21's four difference-in-differences, quoted in PAPER_DRAFT.md 3.5.
    # Same class as 0.1411 and judged the same way on 2026-08-29: a DiD is a
    # difference OF paired differences, and this sweep generates no second-order
    # quantity, so the `paired` set cannot contain the same computation. The
    # collisions are what a set of 3,080 values dense enough to match a random
    # 4dp number 24.9% of the time does to six quoted values. Each is
    # recomputed by name from the cells in verify_published_numbers.py, which
    # is the check that actually establishes them.
    # Two further collisions appeared on 2026-08-30, when wave 23 landed and 288
    # cells joined the corpus. Neither number is new and neither moved: the
    # GENERATOR SETS grew, which is exactly how this gate is supposed to behave
    # as evidence accumulates. Both are judged below on the precedents directly
    # above them, not on convenience.
    "0.6638": "v23 finite-θ under structured B, a July C1 / Gate G2 LOCAL "
              "accuracy from the matched-architecture program — which does not "
              "run on the SHD instrument at all. Same reasoning as 0.6775 and "
              "0.2370 above, and 0.2370 is the gap LCB from the SAME TABLE ROW "
              "as this number, already declared a coincidence on those grounds.",
    # Surfaced 2026-09-01 when wave 22's 288 attention cells enlarged the
    # `paired` set. Both are judged coincidences on the same grounds as 0.6638
    # above -- a named source from a different programme, colliding with a
    # first-order paired difference that has no causal path to it. The decisive
    # evidence is INSTABILITY: at 393 collected cells this sweep flagged
    # 0.0192, 0.4838, 0.8332, 0.9150, 0.9387 and 0.9950; at 504 it flags only
    # 0.9150 and 0.9975. A genuine derivation does not appear and disappear as
    # unrelated cells land. Neither value is recomputed from wave-22 cells
    # anywhere, and both keep their named sources.
    "0.9150": "an EventProp literature accuracy from results/c1_eventprop.md, "
              "which predates wave 22 and does not run on the SHD attention "
              "instrument. The collision is with a paired difference between "
              "two wave-22 cells and is arithmetic, not derivation.",
    "0.9975": "a matched-DFA feedforward accuracy from the 2026-08-25 matched "
              "rerun, same reasoning as 0.9150 and as 0.6638 above: a different "
              "programme, a different instrument, and a collision that did not "
              "exist one hundred cells ago.",
    "0.1122": "the seed-paired DiD at h1024 (H21-2) and at `channels-700` "
              "(H21-4), which are equal to four places. Second-order; see "
              "above.",
    # Both surfaced on 2026-08-29 when wave 21's 168 cells enlarged the derived
    # set. Neither number moved; the generator grew until it happened to reach
    # them, which is what a 22%-dense `paired` set does as a corpus grows.
    "0.0253": "a standard DEVIATION — the sd of the seed-paired h384−h512 "
              "difference. This sweep derives no variances at all, so whatever "
              "`paired` value collides with it is a mean difference and not "
              "the same quantity.",
    "0.9013": "the SuperSpike BPTT reference at e80 on the MATCHED dense-LIF "
              "coincidence task (`RESULT_2026-08-19_A6_CEILING_HEALTH.md`). "
              "That program shares no task, no corpus and no arm with the SHD "
              "instrument, so no cell swept here can produce it — the same "
              "reasoning as 0.9390 and 0.6775 above.",
}

#: Tier C. `(value, primary record, what the number is there)`.
#:
#: Chosen by reading the paper's own sentence for each value and finding the
#: record that produced it, not by taking whichever document happened to contain
#: a matching string: `0.0737` also appears in
#: MEASUREMENT_2026-08-03_RECURRENT_ARM_STABILITY.md as the accuracy
#: `0.073763251`, which has nothing to do with the gap lower bound the paper
#: quotes. An entry whose record no longer contains the value fails, an entry
#: naming a record that does not exist fails, and an entry whose value has left
#: the manuscript fails as stale — so this table cannot rot into a silencer.
PAPER_SOURCES = [
    # --- the July 2026 C1 / Gate G2 track (Section 3.3) ---------------------
    ("0.4912", "results/CAMPAIGN_2026-07-23_CLAIM_FREEZE.md",
     "canonical C1 local-assembly mean, hash c1-118207fbc3eaba53"),
    ("0.6775", "results/c1_sens_capacity.md",
     "capacity-sensitivity local mean, which clears the 0.65 floor"),
    ("0.4900", "results/CAMPAIGN_2026-07-23_CLAIM_FREEZE.md",
     "v13 live ReinforceFeedback local mean"),
    ("0.0737", "results/CAMPAIGN_2026-07-23_CLAIM_FREEZE.md",
     "v13 live ReinforceFeedback gap lower bound"),
    ("0.4838", "results/c1_rfb_em.md",
     "v14 epoch-matched live RFB local mean"),
    ("0.7262", "results/c1_sfb.md", "v15 structured-B local mean"),
    ("0.2567", "results/c1_sfb.md", "v15 structured-B gap lower bound"),
    ("0.6825", "results/c1_sfb_cap.md",
     "v17 structured-by-capacity local mean"),
    ("0.5025", "results/c1_sfb_soft.md", "v21 soft-WTA local mean"),
    ("0.7325", "results/c1_dfa_live.md", "v20 live-DFA local mean"),
    ("0.2601", "results/c1_dfa_live.md", "v20 live-DFA gap lower bound"),
    ("0.3321", "results/c1_dfa_live.md",
     "v20 descriptive chance-normalised gap lower bound, explicitly not a gate"),
    ("0.6638", "results/c1_sfb_finth.md", "v23 finite-theta local mean"),
    ("0.2370", "results/c1_sfb_finth.md", "v23 finite-theta gap lower bound"),
    ("0.6437", "results/c1_sfb_cont.md", "v24 continuous-B local mean"),
    ("0.1380", "results/c1_sfb_cont.md", "v24 continuous-B gap lower bound"),
    ("0.6513", "results/MATCHED_ARCH_DFA_SPIKE_CONTROL.md",
     "P4 spiking-path true-DFA primary arm"),
    # --- the XOR locality flip (Section 3.4) --------------------------------
    ("0.5008", "results/CAMPAIGN_2026-07-23_CLAIM_FREEZE.md",
     "xor_thresh under broadcast error: at chance"),
    ("0.8267", "results/CAMPAIGN_2026-07-23_CLAIM_FREEZE.md",
     "xor_thresh under DFA"),
    ("0.7733", "results/CAMPAIGN_2026-07-23_CLAIM_FREEZE.md",
     "xor_thresh under gradient, the arm DFA passes"),
    # --- the 2026-08-25 matched re-run, which the paper names as the source
    #     of its matched table -----------------------------------------------
    ("0.5000", "results/matched_rerun_2026-08-25/c1_match_feedforward.md",
     "broadcast +-1 three-factor on the feed-forward graph: the lead negative"),
    ("0.5100", "results/matched_rerun_2026-08-25/c1_match_recurrent.md",
     "broadcast +-1 three-factor on the recurrent graph"),
    ("0.0192", "results/matched_rerun_2026-08-25/c1_match_recurrent.md",
     "the lead negative's gap lower bound on the recurrent graph, -0.0192"),
    ("0.7775", "results/matched_rerun_2026-08-25/c1_matched-rl_feedforward.md",
     "RL +-1 broadcast contrast, feed-forward"),
    ("0.8787", "results/matched_rerun_2026-08-25/c1_matched-rl_feedforward.md",
     "RL graded-reward broadcast contrast, feed-forward"),
    ("0.9950", "results/matched_rerun_2026-08-25/c1_matched-rl_feedforward.md",
     "REINFORCE x frozen B_i, the primary gated arm, feed-forward"),
    ("0.9100", "results/matched_rerun_2026-08-25/c1_matched-rl_recurrent.md",
     "RL graded-reward broadcast contrast, recurrent"),
    ("0.9925", "results/matched_rerun_2026-08-25/c1_matched-dfa_feedforward.md",
     "graded error x DFA, feed-forward"),
    ("0.9975", "results/matched_rerun_2026-08-25/c1_matched-dfa_feedforward.md",
     "graded error broadcast: the contrast the honesty note is about"),
    ("0.9875", "results/matched_rerun_2026-08-25/c1_matched-dfa_recurrent.md",
     "graded error x DFA, recurrent"),
    ("0.9150", "results/c1_eventprop.md",
     "SuperSpike BPTT ceiling on the EventProp fixture"),
    # --- the archived A6 ceiling-health sweep (Section 3.6 and the caveat) ---
    ("0.9387", "results/a6_ceiling_health_2026-08-19/a6_report.md",
     "the archived MatchedDfa arm"),
    ("0.8963", "results/a6_ceiling_health_2026-08-19/a6_report.md",
     "the published canonical reference the gap-closed ratio is taken against"),
    ("0.9013", "results/a6_ceiling_health_2026-08-19/a6_report.md",
     "the reference re-run at the canonical e80/lr0.05"),
    ("0.9700", "results/a6_ceiling_health_2026-08-19/a6_report.md",
     "the reference at e320/lr0.05, the best budget swept"),
    ("0.9863", "results/a6_ceiling_health_2026-08-19/matched_80.md",
     "MatchedBroadcastErr, the control that sits above the arm under test"),
    ("0.5113", "results/a6_ceiling_health_2026-08-19/matched_80.md",
     "the archived MatchedRlFlat +-1 baseline"),
    ("0.5250", "results/a6_ceiling_health_2026-08-19/matched_80.md",
     "the archived MatchedRlGraded contrast"),
    # --- elsewhere ----------------------------------------------------------
    ("0.9988", "results/RESULT_2026-08-19_TRACK_B_V130_PASS_WITHDRAWN.md",
     "the withdrawn track-b-rescue v130 gap lower bound"),
    ("0.9390", "results/FINDING_2026-08-24_THE_FORWARD_PASSES_DIFFER_IN_KIND.md",
     "the published 25-tap temporal-convolutional SHD reference: literature, "
     "not a cell of this campaign"),
    # The kernel ablation. Its corpus is `results/kernel_ablation_2026-09-01/` --
    # six PyTorch runs of the pinned third-party reference, not cells of the
    # SHD instrument -- so no generator here can reach any of these however
    # dense the cell corpus becomes. They are machine-written and reproducible
    # from that corpus by `scripts/analyse_kernel_ablation.py`, which is the
    # frozen analyser that established them.
    ("0.9376", "results/RESULT_2026-09-02_THE_KERNEL_ABLATION.md",
     "the pinned reference mean, and the target HK-4 gates the series on"),
    ("0.6276", "results/RESULT_2026-09-02_THE_KERNEL_ABLATION.md",
     "Arm B: the same reference with its temporal kernel reduced to one tap"),
    ("0.3111", "results/RESULT_2026-09-02_THE_KERNEL_ABLATION.md",
     "K = mean(A) - mean(B), what the 25-tap kernel is worth. A difference of "
     "two means from that corpus"),
    ("0.2044", "results/RESULT_2026-09-02_THE_KERNEL_ABLATION.md",
     "HK-2: the distance from Arm B to the instrument's 0.8320. It crosses the "
     "two corpora, so no single generator could reach it either"),
    # The membrane ablation, `results/membrane_ablation_2026-09-02/`. Same
    # reasoning: six PyTorch runs of the pinned reference, reproducible by
    # `scripts/analyse_membrane_ablation.py`, and not cells of the instrument.
    ("0.1067", "results/RESULT_2026-09-02_THE_MEMBRANE_ABLATION.md",
     "the reference's lead over the instrument on the RE-MEASURED Arm A "
     "(0.9387 - 0.8320). The manuscript's 0.087 is the same quantity against "
     "the pinned 0.9376, and both are quoted where each belongs"),
    ("0.8200", "results/RESULT_2026-09-02_THE_MEMBRANE_ABLATION.md",
     "the per-step membrane retention of `LIFNode(tau=5.5556)`, MEASURED by "
     "constructing the neuron and stepping it -- not an accuracy at all, so no "
     "generator over cell accuracies could reach it"),
]

#: Wave documents whose numbers this sweep cannot derive, and why. Naming them
#: is the point: the date window used to exclude W1 by accident, so the script
#: claimed to have checked "every wave result" while never loading the cells
#: behind one of them. A document listed here is reported as UNCHECKED on every
#: run and is excluded from the closing claim — it is neither verified nor
#: refuted, and must not be mistaken for either.
UNCHECKED = {
    "RESULT_2026-08-19_W1_ATTENTION_AT_CONVERGENCE.md":
        "wave 1 predates both cell corpora in CORPORA; six of its numbers "
        "(+0.0912, 0.0063, 0.0069, 0.7509, -0.2675, -0.5009) cannot be "
        "derived from any cell on disk, so this sweep cannot judge them",
}

#: A four-decimal number, not preceded by `=` or a digit (so `|a−b|=0.0002` and
#: version strings do not match) and not followed by `%`.
NUMBER = re.compile(r"(?<![=\w.\d])([-+−]?[01]\.\d{4})(?![\d%])")

#: Half a unit in the fourth decimal place — a quotation either rounds to the
#: computed value or it does not. The first version used 1.5e-4 "for the
#: rounding of the quotation", which is 1.5 units of the last place and let a
#: number match a neighbour it had nothing to do with.
TOL = 5e-5

#: Numbers that are correct and come from a corpus these documents do not own.
#: `(value, why)` — and an entry that stops being needed fails the check.
ELSEWHERE = [
    ("0.7378", "the converged ff+fixed ceiling, h1024/e400, from "
               "results/shd_instrument_v4/width-converged (mean 0.737780, n=3); "
               "cited by W3, W6 and W7 and by shd_attention.rs"),
    # Quantities this sweep deliberately does not generate, each identified and
    # each verified by name in verify_published_numbers.py rather than guessed
    # at here. Generating them would take the derived set from ~1,000 to ~7,000
    # and the coincidence rate from 9% to 68%.
    ("0.0453", "C-2, a difference OF gains across the resolution ladder; "
               "checked by name in verify_published_numbers.py"),
    ("0.1411", "M-2, a difference OF gains across the substrate; checked by "
               "name in verify_published_numbers.py"),
    ("0.1207", "W6-3, gain(e20) − gain(e400): second order"),
    ("0.2145", "H23-2, gain(e100) − gain(e400) at h1024/d32L4: a difference OF "
               "gains across the budget axis, and second order for the same "
               "reason 0.0453 and 0.1411 are. Both halves ARE cell quantities "
               "and both are swept: +0.0827 from wave 23 and the archived "
               "-0.1318 from wave 18. It is their difference this sweep does "
               "not generate"),
    # Wave 24. Same class as every DiD before it: a difference OF seed-paired
    # differences, second order, and not a quantity this sweep generates. The
    # wave's other DiDs collide with a first-order value and are declared in
    # KNOWN_COINCIDENCE; this one does not.
    ("0.1183", "H24-3, the seed-paired DiD at h128/d32L2 at e100 -- the first "
               "shuffle contrast this campaign has measured at any budget but "
               "e400. Second order"),
    # The manipulation audit, not the accuracy. `apply_temporal` records what
    # each destruction operator actually did to the input, and this sweep
    # generates quantities from `accuracy` alone -- so no generator can reach a
    # relocated fraction however dense it gets. They are cell fields all the
    # same, machine-written into every manipulated cell, and the wave-24 result
    # quotes them because they are what makes `reversed` a displacement control
    # rather than a claim about one.
    ("0.9969", "the mean `temporal_audit.relocated_fraction` over the wave's "
               "120 `channel-shuffled` cells"),
    ("0.9972", "the same, over its 48 `bin-shuffled` cells. The `reversed` "
               "figure of 0.9986 is NOT here: a first-order value happens to "
               "collide with it, so the sweep reaches it and needs no entry"),
    # Waves 26 and 27. The read-out probe is a SECOND corpus -- 24
    # `probes/*.jsonl` files carrying `normalised_entropy`, `q_norm` and
    # `k_norm` per epoch -- and this sweep loads `*.json` cells and reads
    # `accuracy` from them, so no generator reaches a probe quantity however
    # dense the cells get. Same reason as the `relocated_fraction` pair above.
    # Every figure below is printed by `scripts/aws/analyse_wave26.py`, the
    # wave's frozen analyser, and is reproduced verbatim in
    # `results/shd_attention_campaign_v3/VERDICTS_W26.md`.
    ("0.0801", "H26-1a, the d32l2 control's mean normalised attention entropy "
               "at e400 (n=12). A probe field, not an accuracy"),
    ("0.2118", "H26-1a, the d32l4 entropy drop e100 -> e400 (0.2138 -> 0.0021). "
               "A difference of probe quantities, so second order on a corpus "
               "this sweep does not load at all"),
    ("0.1216", "H26-1a's specificity clause: the d32l4 drop of 0.2118 less the "
               "d32l2 drop of 0.0902. A difference OF differences of probe "
               "quantities, and the number the clause FAILED on -- the "
               "registered margin was >= 0.15"),
    # Wave 27. A different cell field, not a different corpus.
    ("0.7035", "H27-6's rate-arm accuracy on the held-out-speaker validation "
               "split. The cells carry it beside `accuracy`, which is the test "
               "split and the only field this sweep generates from; the two are "
               "different numbers on different data. Registered as model "
               "selection only -- no headline number, no DiD, no bar"),
    # Wave 25. The same class again, one order further out for the second.
    ("0.2631", "H25-2, the seed-paired DiD under `channel-shuffled` at "
               "h128 / `fixed-t100`. Second order"),
    ("0.1308", "H25-2 at `fixed-t100`: DiD(channel) - DiD(bin). A difference OF "
               "second-order quantities, so further out than the DiDs "
               "themselves, exactly as W22's 0.0759 range is"),
    # Wave 22. Every DiD is a difference OF seed-paired differences and is
    # therefore second order, which this sweep does not generate -- the same
    # reason W21's DiDs needed handling. The five below are the wave-22 DiDs
    # that no first-order value happens to collide with; the other seven do
    # collide and are declared in KNOWN_COINCIDENCE instead. All twelve come
    # from `analyse_wave22.py`, are reproduced verbatim in
    # `results/shd_attention_campaign_v2/VERDICTS_W22.md`, and were recomputed
    # by a second implementation importing nothing from the analyser.
    ("0.0893", "H22-1, the seed-paired DiD at h512/d32L1. Second order"),
    ("0.1119", "H22-1, the seed-paired DiD at h128/fixed-t250/d32L4. Second "
               "order"),
    ("0.1145", "H22-1, the seed-paired DiD at h128/d32L2. Second order"),
    ("0.1161", "H22-1, the seed-paired DiD at h128/fixed-t500/d32L4, and the "
               "finest rung of H22-4. Second order"),
    ("0.1331", "H22-1, the seed-paired DiD at h128/d64L4. Second order"),
    ("0.0759", "W22, the range of the twelve DiDs (+0.1369 max - +0.0610 min). "
               "A difference OF second-order quantities, so further out than "
               "the DiDs themselves"),
    ("0.1429", "H21-3, the Spearman rank correlation between the six per-width "
               "gains and their DiDs. A rank statistic over a ladder is not a "
               "cell quantity and this sweep generates no such thing; it is "
               "recomputed from the cells by name in "
               "verify_published_numbers.py, which reads -0.1429 (exactly -1/7). "
               "The paper printed -0.1430 until 2026-09-29"),
    ("0.1430", "the same H21-3 rho as 0.1429, as the frozen W22 record prints "
               "it (rounded from -0.143); records are not edited after the fact"),
    ("0.0039", "W5-3, the movement of a contrast between two budgets: second order"),
    ("0.1058", "the published-2ms gain quoted in W3 and W8 between arms whose "
               "seed sets overlap on fewer than three seeds"),
    ("0.0242", "a per-seed SPREAD, not a mean; this sweep derives no variances"),
    # Waves 15-17. The three headline numbers are means of a MERGED arm -- the
    # archived twelve seeds plus wave 17's twenty -- and this sweep groups by
    # stem, so `r1cal` and `w17hdl` are separate groups and their union is not
    # generated. The two gaps are differences OF gains and the sd is a variance.
    # Each is checked by name in verify_published_numbers.py.
    # Waves 18-19. The depth ladder's accuracy columns are MEDIANS over the
    # shared seeds, and this sweep generates means, extremes and per-seed values
    # and deliberately no medians. Recomputed by name in
    # verify_published_numbers.py. They are printed beside a MEAN paired gain,
    # which is why that document says in as many words not to subtract them.
    ("0.7228", "H18-1 L1 attention median at h1024"),
    ("0.7767", "H18-1 L2 attention median at h1024"),
    ("0.7838", "H18-1 L3 attention median at h1024, the rung whose norm of "
               "1.347 breaks H18-2"),
    # Wave 21. Every DiD is a difference OF gains over a FOUR-arm seed
    # intersection, which is second order twice over and exactly what this
    # sweep refuses to generate for the coincidence-rate reason above. All
    # eight are listed, not only the three the sweep could not reach: the other
    # five happen to coincide with a value some pair of arms produces, and
    # without an entry here they would be credited to a generator that did not
    # produce them. That is the 0.9390 relabelling defect, and the precedence
    # rule that fixed it only works if the value is named. Each is recomputed
    # by name in verify_published_numbers.py, seed-paired across all four arms.
    ("0.1205", "W21 DiD at h128, the registered anchor"),
    ("0.0862", "W21 DiD at h256 (H21-1)"),
    ("0.0767", "W21 DiD at h384 (H21-1)"),
    ("0.0968", "W21 DiD at h512 (H21-1)"),
    ("0.1881", "W21 DiD at h768, the largest in the wave against the smallest "
               "positive gain — the clearest single case of H21-3 failing"),
    ("0.1122", "W21 DiD at h1024 (H21-2, NOT MET) and at h128/channels-700 "
               "(H21-4); the two operating points agree to four places"),
    ("0.0959", "W21 DiD at h128/published-10ms (H21-4)"),
    ("0.6093", "H18-1 L4 attention median at h1024"),
    # Wave 20. Merged `w13rec`/`w14sub` + `w20rec` arms and one difference OF
    # gains — the two shapes this sweep does not generate, for the same reasons
    # as waves 15-17 above. All eight are recomputed from the cells by name in
    # verify_published_numbers.py, with an implementation that shares no code
    # with the frozen analyser; writing that one first produced +0.1568 for the
    # difference of gains by averaging two gains over different seed sets, and
    # the disagreement is what showed the pairing had been dropped.
    ("0.5187", "H20-1 recurrent rate mean over the 24 shared seeds, merged arm"),
    ("0.7944", "H20-1 recurrent attention mean over the same 24, merged arm"),
    ("0.2757", "H20-1 recurrent paired gain, merged arm"),
    ("0.8275", "H20-1 feed-forward attention mean at n=32, merged arm"),
    ("0.1551", "H20-1 difference of gains, seed-paired across all four arms: "
               "second order, and the campaign's registered statistic"),
    ("0.4813", "H20-4 recurrent headroom, 1 - a merged-arm mean"),
    ("0.5728", "H20-4 recurrent gain over headroom: a ratio of second-order "
               "quantities"),
    ("0.4080", "H20-4 feed-forward gain over headroom: the same"),
    ("0.7057", "H17-1 rate mean at n=32, a merged r1cal/w1 + w17hdl arm; "
               "checked by name in verify_published_numbers.py"),
    ("0.8332", "H17-1 attention mean at n=32, merged; checked by name in "
               "verify_published_numbers.py"),
    ("0.1275", "H17-1 paired gain at n=32, merged; checked by name in "
               "verify_published_numbers.py"),
    ("0.0206", "H16-1 gap h256 - h384, a difference OF gains; checked by name "
               "in verify_published_numbers.py"),
    ("0.0116", "H16-1 gap h384 - h512, the negative one that breaks the chain; "
               "a difference OF gains, checked by name in "
               "verify_published_numbers.py"),
    ("0.0253", "the sd of the seed-paired h384-h512 difference; a per-seed "
               "SPREAD, and this sweep derives no variances"),
    ("0.7556", "ff+fixed(e10)/ff+fixed(e400): a ratio across budgets, which is "
               "a two-axis comparison"),
    ("0.9029", "attn(e5)/attn(e400): the same, and verified by name"),
    # `0.9995` — attn(e20)/attn(e400) — was here until 2026-08-28 and was
    # deleted because the sweep declared it stale, which is the entry doing its
    # job in the direction nobody plans for. Collecting wave 18's hundred cells
    # and wave 21's first sixty enlarged the comparable-pair set enough that the
    # ratio now falls out of the `pooled` generator directly. The number did not
    # change and W6 still quotes it; it stopped needing an exception, so the
    # exception had to go. An ELSEWHERE list that only ever grows is a list that
    # has stopped meaning "the cells cannot produce this".
    ("0.6108", "AZ8-6's *would-be* gain, and the one number in the Azure result "
               "that this sweep should not be able to derive. It is the d64/L4 "
               "arm paired against its rate control over all twelve seeds "
               "INCLUDING the six that fail the validity gate (-0.610792); the "
               "sweep pairs valid cells only, which is why it cannot reach it. "
               "The document prints it to say what the arm would have scored "
               "and that the arm is VOIDED — a number published in order to be "
               "refused. Deriving it would mean the sweep had started pairing "
               "degenerate cells."),
]


def load() -> dict[str, dict[int, tuple[float, bool]]]:
    """`{configuration: {seed: (accuracy, passes the validity gate)}}`."""
    groups: dict[str, dict[int, tuple[float, bool]]] = {}
    plans = discover_corpus_plans(*CORPORA)
    for root in CORPORA:
        for path in sorted(root.glob("*.json")):
            match = re.match(r"(.+)__s(\d+)\.json$", path.name)
            if not match:
                continue
            try:
                cell = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            if not isinstance(cell, dict) or "accuracy" not in cell:
                continue
            problems, _ = validate_cell(cell, path.stem, plans, legacy_no_plan=True)
            groups.setdefault(match.group(1), {})[int(match.group(2))] = (
                cell["accuracy"], not problems,
            )
    return groups


#: The generators, strongest-first, as they are reported. A number is credited to
#: the FIRST one that can produce it.
#:
#: They are kept apart because they are not equally good evidence, and the single
#: number this script used to print hid that. `arm` is one configuration's own
#: mean, extremes, headroom or a per-seed value: 679 quantities, so a random 4dp
#: value matches one 6.8% of the time. `paired` is anything computed over two
#: comparable arms' shared seeds: 2,720 quantities and 27.2%, which is where
#: essentially all of the global density lives. `pooled` is a cross-arm
#: difference or ratio over each arm's own seeds: 287 quantities and 2.9%.
#:
#: A document whose numbers rest on `arm` has been checked against a sparse set.
#: One whose numbers rest on `paired` has been checked against a set that would
#: accept one number in four by accident. Same word — "derivable" — and very
#: different evidence, so the run now says which.
TIERS = ("arm", "paired", "pooled")


def operating_point(stem: str) -> tuple[str, ...]:
    """Everything that must match for two arms to be comparable.

    A gain is always between two arms at the SAME operating point, so the
    key is the stem with its wave label, its arm, and its attention shape
    removed — width, budget, contract, geometry, temporal condition and
    surrogate scale all have to agree. Pairing on the wave label instead was
    too tight: the campaign's whole reuse design is a wave comparing its own
    treatment against a control recorded by an earlier one.
    """
    parts = stem.split("__")
    # The platform is NOT dropped. Everything else here exists to let arms
    # from different waves pair; this is the one axis on which they must
    # not, because a cross-platform pair is a libm difference wearing a
    # gain's clothes.
    platform = WAVE_PLATFORM.get(parts[0], FLEET)
    return (platform,) + tuple(
        p for p in parts[1:]
        if not p.startswith(("ff-", "rec-"))        # drop the arm
        and not re.fullmatch(r"d\d+l\d+", p))       # drop the attention shape


def derivable(groups) -> dict[str, set[float]]:
    """What the cells can produce, split by generator. Absolute, 4dp.

    Was a single set, and `main` reported one coincidence rate over it. That
    rate reached 31% as the corpora grew to 97 configurations, at which point
    "every number follows from the cells" was about three times better than
    chance and read like a proof. Splitting the set does not make the check
    stronger; it makes the run say where its strength actually is.
    """
    out: dict[str, set[float]] = {tier: set() for tier in TIERS}
    tier = "arm"

    def add(value: float) -> None:
        if isinstance(value, float) and value == value:
            out[tier].add(round(abs(value), 4))

    valid: dict[str, dict[int, float]] = {}
    for stem, seeds in groups.items():
        passing = {s: a for s, (a, ok) in seeds.items() if ok}
        every = {s: a for s, (a, _) in seeds.items()}
        for pool in (passing, every):
            if not pool:
                continue
            values = list(pool.values())
            add(sum(values) / len(values))
            add(min(values))
            add(max(values))
            add(1.0 - sum(values) / len(values))   # headroom
            for value in values:
                add(value)
        if passing:
            valid[stem] = passing

    # Only pairs WITHIN a wave. All-pairs over 71 configurations is 2,485
    # comparisons, most of them meaningless — wave 3's h1024 arm against wave
    # 13's rec+fixed — and the resulting set was dense enough that a random
    # number in [0,1] matched something 73% of the time. A check that explains
    # three numbers in four by coincidence is not a check. Restricting to the
    # comparisons a wave document actually makes is what gives a clean pass its
    # meaning; `report_power` below states the residual rate rather than
    # asserting there is none.
    def comparable(a: str, b: str) -> bool:
        """Same operating point, or differing on exactly ONE axis of it.

        The campaign compares one axis at a time: intact against bin-shuffled,
        one contract against another along the resolution ladder, one surrogate
        scale against another. Requiring the operating points to be identical
        misses every one of those; allowing any pair at all is what made the
        derived set dense enough to explain three numbers in four by accident.
        """
        left, right = operating_point(a), operating_point(b)
        if left == right:
            return True
        if len(left) != len(right):
            # A temporal tag present on one side and absent on the other is a
            # one-axis difference too: `intact` is written by omission.
            longer, shorter = (left, right) if len(left) > len(right) else (right, left)
            return len(longer) == len(shorter) + 1 and all(p in longer for p in shorter)
        return sum(1 for x, y in zip(left, right) if x != y) == 1

    gains: list[float] = []
    tier = "paired"
    for (left_stem, left), (right_stem, right) in itertools.combinations(valid.items(), 2):
        if not comparable(left_stem, right_stem):
            continue
        shared = sorted(set(left) & set(right))
        if len(shared) < 3:
            continue
        gains.append(sum(left[s] - right[s] for s in shared) / len(shared))
        deltas = [left[s] - right[s] for s in shared]
        add(sum(deltas) / len(deltas))                                    # paired
        # Means over the intersection, and their headroom. A wave that loses
        # different seeds in each arm reports the PAIRED mean, not the arm's own
        # mean over everything it completed, and the paper's headroom figures are
        # taken from those. Wave 14's 0.4738 is `1 - 0.5262` on ten pairs, and
        # without this it looked like a number the cells could not produce.
        left_paired = sum(left[s] for s in shared) / len(shared)
        right_paired = sum(right[s] for s in shared) / len(shared)
        for mean in (left_paired, right_paired):
            add(mean)
            add(1.0 - mean)
        if right_paired:
            add(left_paired / right_paired)
        for delta in deltas:       # per-seed gains, quoted individually by W11
            add(delta)
        left_mean = sum(left.values()) / len(left)
        right_mean = sum(right.values()) / len(right)
        tier = "pooled"
        add(left_mean - right_mean)                                       # pooled
        if right_mean:
            add(left_mean / right_mean)                                   # ratio
        tier = "paired"

    # Second-order quantities — differences OF gains, which is what every
    # two-sided hypothesis in this campaign is — are deliberately NOT generated
    # here. Adding all pairs of gains took the derived set from 921 to 7,220 and
    # the coincidence rate from 8.6% to 67.7%: at that density the sweep
    # "explains" two numbers in three by accident and stops being evidence. They
    # are verified individually in `verify_published_numbers.py`, which names
    # each derivation instead of guessing it, and are listed in ELSEWHERE with a
    # pointer to that check.
    #
    # Credit each value once, to the strongest generator that reaches it. Without
    # this the tiers overlap and the per-tier counts below would sum to more than
    # the numbers actually checked.
    seen: set[float] = set()
    for name in TIERS:
        out[name] -= seen
        seen |= out[name]
    return out


def explain(value: float, tiers: dict[str, set[float]]) -> str | None:
    """The strongest generator that reaches `value`, or None."""
    for name in TIERS:
        if any(abs(value - k) <= TOL for k in tiers[name]):
            return name
    return None


def sweep_paper(tiers: dict[str, set[float]], allowed: set[str]) -> tuple[dict[str, int], int, int, list[str], list[str]]:
    """Sweep `PAPER_DRAFT.md` at three named tiers.

    Returns `(cells, elsewhere, traced, unexplained, complaints)`, where `cells`
    is keyed by the generator that reached each number. The tiers are returned
    separately rather than summed because a paper number backed by a named run
    record is not the same evidence as one recomputed from cells, and a number
    reached only by a paired statistic is not the same evidence as one that is a
    configuration's own mean. A single "checked" count would erase both.
    """
    complaints: list[str] = []
    empty = {tier: 0 for tier in TIERS}
    if not PAPER.is_file():
        return empty, 0, 0, [], [f"{PAPER} is missing; the manuscript sweep did not run"]

    text = PAPER.read_text()
    sources: dict[str, tuple[str, str]] = {}
    for value, relpath, what in PAPER_SOURCES:
        if value in sources:
            complaints.append(f"PAPER_SOURCES names {value} twice")
        sources[value] = (relpath, what)
        doc = ROOT / relpath
        if Path(relpath).name in PAPER_SIDE:
            complaints.append(
                f"{value} is traced to {relpath}, which is one of the paper's "
                f"own artefacts; that is the claim written twice, not provenance")
            continue
        if not doc.is_file():
            complaints.append(f"{value} is traced to {relpath}, which does not exist")
            continue
        if value not in doc.read_text():
            complaints.append(
                f"{value} is traced to {relpath}, which no longer contains it "
                f"({what}) — the paper and its source have drifted apart")

    cells = dict(empty)
    elsewhere = traced = 0
    coincident: list[tuple[str, str, str]] = []
    unexplained: list[str] = []
    quoted: set[str] = set()
    for raw in sorted({m.group(1) for m in NUMBER.finditer(text)}):
        value = round(abs(float(raw.replace("−", "-").replace("+", ""))), 4)
        plain = f"{value:.4f}"
        quoted.add(plain)
        # A NAMED source wins over a derivation, and the order matters.
        #
        # Crediting the cells first silently relabels provenance. On 2026-08-28,
        # after 242 cells were collected, three paper numbers with explicit
        # sources became cell-derivable and were reported as "derived from the
        # cells": `0.6775` and `0.2370` from the July C1 track, and — decisively
        # — `0.9390`, a **published 25-tap temporal-convolutional SHD result
        # from another paper**, which cannot be derived from this campaign at
        # all. At 22% density in the `paired` generator, coincidences of this
        # kind are expected rather than surprising.
        #
        # So an entry a human wrote and checked outranks a numerical match this
        # script found. The overlaps are still reported below, because an entry
        # that has become genuinely derivable should be retired and only a human
        # can tell that from a coincidence.
        generator = explain(value, tiers)
        if plain in allowed:
            elsewhere += 1
            if generator:
                coincident.append((plain, "ELSEWHERE", generator))
        elif plain in sources:
            traced += 1
            if generator:
                coincident.append((plain, sources[plain][0], generator))
        elif generator:
            cells[generator] += 1
        else:
            unexplained.append(raw)

    if len(quoted) < MIN_PAPER_NUMBERS:
        complaints.append(
            f"only {len(quoted)} distinct numbers found in {PAPER.name}, below "
            f"the floor of {MIN_PAPER_NUMBERS}; the pattern or the file has "
            f"changed and this sweep is now covering less than it claims")
    overlapping = {plain for plain, _, _ in coincident}
    for plain, source, generator in sorted(coincident):
        if plain in KNOWN_COINCIDENCE:
            continue
        complaints.append(
            f"{plain} has a named source ({source}) AND is reachable by the "
            f"`{generator}` generator, and no judgement is recorded. It is "
            f"credited to the named source. If the derivation is genuine, "
            f"retire the entry; if it is a coincidence, declare it in "
            f"KNOWN_COINCIDENCE with the reason. A human decides which.")
    for plain in sorted(set(KNOWN_COINCIDENCE) - overlapping):
        complaints.append(
            f"KNOWN_COINCIDENCE still declares {plain}, which no generator "
            f"reaches any more. The judgement it records is about a collision "
            f"that has gone; delete it.")
    for value in sorted(set(sources) - quoted):
        complaints.append(
            f"PAPER_SOURCES still names {value} ({sources[value][0]}), which is "
            f"no longer quoted in the manuscript; delete the entry")
    return cells, elsewhere, traced, unexplained, complaints


def report_power(known: set[float], samples: int = 20000) -> float:
    """How often a random four-decimal value in [0, 1] matches by coincidence.

    Stated in the output because it is the strength of the check. A clean pass
    against a dense set means nothing, and the only honest way to publish "every
    number is derivable" is beside the rate at which any number would be.
    """
    import random

    rng = random.Random(20260823)
    ordered = sorted(known)
    import bisect

    hits = 0
    for _ in range(samples):
        value = round(rng.uniform(0.0, 1.0), 4)
        i = bisect.bisect_left(ordered, value - TOL)
        if i < len(ordered) and ordered[i] <= value + TOL:
            hits += 1
    return hits / samples


def main() -> int:
    groups = load()
    if len(groups) < 50:
        print(f"only {len(groups)} configurations loaded; the corpora are not "
              "where this expects them", file=sys.stderr)
        return 1
    cells = sum(len(seeds) for seeds in groups.values())
    if cells < MIN_CELLS:
        print(f"{cells} cells loaded from {len(CORPORA)} corpora, below the "
              f"floor of {MIN_CELLS}. A corpus has moved, been renamed, or was "
              f"never added to CORPORA. Do NOT read the report below as "
              f"'these numbers are underivable' — the cells that derive them "
              f"are not being read.", file=sys.stderr)
        return 1
    if len(DOCUMENTS) < MIN_DOCUMENTS:
        print(f"{len(DOCUMENTS)} wave-result documents matched, below the floor "
              f"of {MIN_DOCUMENTS}; the glob has narrowed or the directory has "
              f"moved", file=sys.stderr)
        return 1

    tiers = derivable(groups)
    known = set().union(*tiers.values())
    allowed = {value for value, _ in ELSEWHERE}
    unexplained: list[tuple[str, str]] = []
    seen_allowed: set[str] = set()
    checked = 0
    silent: list[str] = []
    #: (document, value, generator) for wave-result numbers that have a named
    #: source AND are reachable by a generator. Reported rather than hidden: an
    #: entry that has become genuinely derivable should be retired, and only a
    #: human can tell that from a coincidence.
    wave_coincident: list[tuple[str, str, str]] = []

    print(f"{len(known)} distinct quantities derivable from {len(groups)} "
          f"configurations, by generator:")
    for name in TIERS:
        print(f"  {name:<8} {len(tiers[name]):>5} quantities   a random 4dp value "
              f"in [0,1] matches one {100 * report_power(tiers[name]):.1f}% of "
              f"the time")
    print(f"  tolerance {TOL}. A number reached only by `paired` has been checked "
          f"against a set\n  that would accept one value in four by accident; say "
          f"so rather than calling both\n  outcomes derivable and leaving it "
          f"there.\n")
    for doc in DOCUMENTS:
        if doc.name in UNCHECKED:
            print(f"  [----] {doc.name[:64]:<64} UNCHECKED: {UNCHECKED[doc.name]}")
            continue
        numbers = sorted({m.group(1) for m in NUMBER.finditer(doc.read_text())})
        bad = []
        by_tier = {name: 0 for name in TIERS}
        for text in numbers:
            checked += 1
            value = round(abs(float(text.replace("−", "-").replace("+", ""))), 4)
            plain = f"{value:.4f}"
            # A NAMED source outranks a derivation here for the same reason it
            # does in `sweep_paper` — and until 2026-08-29 this loop had the
            # precedence the other way round.
            #
            # `sweep_paper` was fixed when a published result from ANOTHER paper
            # (0.9390) was reported as "derived from the cells". The identical
            # defect survived here, unexamined, because no wave result had yet
            # quoted a number that was both named in ELSEWHERE and reachable by
            # coincidence. Wave 21 quotes five: its DiDs at h256, h384, h512,
            # h1024 and h128/channels-700 are all reachable by the `paired`
            # generator, which at 22% density reaches roughly one value in four
            # by accident and which this file explicitly REFUSES to let generate
            # a difference of gains. Crediting them to the cells would have
            # relabelled the campaign's lead statistic as something the sweep
            # had derived, in the one document where that matters most.
            generator = explain(value, tiers)
            if plain in allowed:
                seen_allowed.add(plain)
                if generator:
                    wave_coincident.append((doc.name, plain, generator))
                continue
            if generator:
                by_tier[generator] += 1
                continue
            bad.append(text)
        if bad:
            mark, status = "FAIL", f"UNEXPLAINED: {', '.join(bad)}"
        elif not numbers:
            # `RESULT_2026-08-20_W4_RECURRENT_ARM_IS_UNUSABLE.md` is 93 lines
            # long and quotes no four-decimal number at all. It printed `ok` for
            # as long as this sweep has existed -- the same word as a document
            # whose forty numbers were each recomputed. A sweep that finds
            # nothing to check has not checked anything.
            mark, status = "none", "NOTHING TO CHECK: no four-decimal number here"
            silent.append(doc.name)
        else:
            mark = "ok  "
            status = "  ".join(f"{name} {by_tier[name]}" for name in TIERS
                               if by_tier[name])
        print(f"  [{mark}] {doc.name[:64]:<64} {status}")
        unexplained += [(doc.name, b) for b in bad]

    if wave_coincident:
        print()
        for doc_name, plain, generator in sorted(wave_coincident):
            print(f"  PROVENANCE: {plain} in {doc_name[:52]} has a named source "
                  f"AND is reachable by `{generator}`. Credited to the source. "
                  f"Retire the ELSEWHERE entry if the derivation is genuine; "
                  f"declare it if it is a coincidence.")
        print(f"  {len(wave_coincident)} wave-result value(s) credited to a "
              f"named source that a generator also reaches.")

    paper_cells, paper_elsewhere, paper_traced, paper_bad, paper_complaints = \
        sweep_paper(tiers, allowed)
    # ELSEWHERE entries cited only by the manuscript are not stale. Before the
    # paper was swept they could not be seen at all, so staleness was measured
    # against a corpus that excluded one of the two readers.
    for raw in {m.group(1) for m in NUMBER.finditer(PAPER.read_text())} if PAPER.is_file() else set():
        plain = f"{round(abs(float(raw.replace(chr(8722), '-').replace('+', ''))), 4):.4f}"
        if plain in allowed:
            seen_allowed.add(plain)

    stale = [v for v, _ in ELSEWHERE if v not in seen_allowed]
    # A named exclusion that no longer exists is an exclusion hiding nothing,
    # and would let a document be dropped by a rename rather than by a decision.
    missing = [n for n in UNCHECKED if not (ROOT / "results" / n).is_file()]
    if missing:
        print(f"STALE entries in UNCHECKED — these documents are gone: {missing}")
    print()
    paper_from_cells = sum(paper_cells.values())
    total = paper_from_cells + paper_elsewhere + paper_traced + len(paper_bad)
    print(f"  [{'ok  ' if not (paper_bad or paper_complaints) else 'FAIL'}] "
          f"{PAPER.name[:64]:<64} {total} numbers")
    print(f"         tier A, derived from the cells      {paper_from_cells}"
          f"   ({', '.join(f'{n} {paper_cells[n]}' for n in TIERS if paper_cells[n])})")
    print(f"         tier B, named in ELSEWHERE          {paper_elsewhere}")
    print(f"         tier C, traced to a named record    {paper_traced}")
    print(f"  tier C is NOT derivation. It establishes that the value is still "
          f"present in one named,\n  machine-written run record and that the "
          f"record still exists — not that every occurrence\n  in the manuscript "
          f"refers to it. Read it as weaker than tier A, because it is.")
    for complaint in paper_complaints:
        print(f"  PROVENANCE: {complaint}")
    if KNOWN_COINCIDENCE:
        print(f"  {len(KNOWN_COINCIDENCE)} value(s) have a named source that a "
              f"generator also reaches by coincidence; each is declared with "
              f"its reason and credited to the source, not the generator.")
    if paper_bad:
        print(f"  {len(paper_bad)} number(s) in {PAPER.name} with no tier at all: "
              f"{', '.join(paper_bad)}")
    swept = len(DOCUMENTS) - len(UNCHECKED) - len(silent)
    if silent:
        print(f"\n{len(silent)} document(s) carry no four-decimal number and so "
              f"were not checked by this sweep,\nand are excluded from the claim "
              f"below: {', '.join(silent)}")
    print(f"\n{checked} numbers checked across {swept} wave results")
    if UNCHECKED:
        print(f"{len(UNCHECKED)} wave result(s) this sweep cannot judge, "
              f"listed above and excluded from the claim below")
    if stale:
        print(f"STALE entries in ELSEWHERE — no longer cited, delete them: {stale}")
    if unexplained:
        print(f"{len(unexplained)} number(s) the cells cannot produce:")
        for name, text in unexplained:
            print(f"  {name}: {text}")
    if unexplained or stale or missing or paper_bad or paper_complaints:
        return 1
    # The claim names what was actually swept. It used to say "every wave
    # result" while a date window silently held one back.
    print(f"every number in the {swept} swept wave results follows from the cells, "
          f"and every\nnumber in {PAPER.name} is derived from them ({paper_from_cells}), "
          f"named in ELSEWHERE ({paper_elsewhere}),\nor traced to a named primary "
          f"record ({paper_traced})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
