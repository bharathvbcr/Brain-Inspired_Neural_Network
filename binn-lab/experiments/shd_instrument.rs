//! Native backend and parity probe for the SHD instrument calibration.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use binn_data::{
    frame_events, read_event_cache, read_event_cache_count, read_speaker_sidecar, FramedShdSample,
    FrequencyGeometry, ShdEventContract,
};
use binn_lab::{authorize_campaign, CampaignKind};
use rayon::prelude::*;

use binn_lab::gradient_clip::{clip_by_global_norm, ClipOutcome};
use binn_lab::timestamp::{iso8601_utc, unix_seconds};
use binn_learn::shd_attention::{AttentionConfig, AttentionParams, AttentionProbe, ReadoutVariant};
use binn_learn::shd_matched_arms::ArmAdam;
use binn_learn::Numerics;
use binn_learn::{apply_temporal, TemporalAudit, TemporalCondition};
use binn_learn::{
    load_epoch_orders, one_cycle_lr, shd_matched_forward_arm_tau,
    shd_matched_loss_and_gradient_arm, shd_matched_loss_only_and_gradient_arm_tau_with_workspace,
    MatchedArm, MatchedShdSample, PortableRng, ShdArmGradient, ShdArmWeightLayout, ShdArmWeights,
    ShdArmWorkspace, ShdMatchedWeights,
};

fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("shd-instrument: {error}");
            ExitCode::from(2)
        }
    }
}

fn run(args: Vec<String>) -> Result<(), String> {
    let command = args.first().map(String::as_str).unwrap_or("help");
    match command {
        "fixture-hashes" => {
            authorize_campaign(CampaignKind::Parity)?;
            fixture_hashes(&args[1..])
        }
        "parity" => {
            authorize_campaign(CampaignKind::Parity)?;
            parity(&args[1..])
        }
        "init" => {
            authorize_campaign(CampaignKind::Calibration)?;
            init(&args[1..])
        }
        "train-cell" => {
            authorize_campaign(CampaignKind::Calibration)?;
            train_cell(&args[1..])
        }
        "eval-test" => {
            authorize_campaign(CampaignKind::Calibration)?;
            eval_test(&args[1..])
        }
        // Reads two files and prints counts. Trains nothing, claims nothing,
        // and exists so a plan can get its post-split `--n-train` from the data
        // rather than from arithmetic done by hand.
        "speaker-split" => {
            authorize_campaign(CampaignKind::Parity)?;
            speaker_split(&args[1..])
        }
        // Validity check on the instrument, not a campaign: it trains nothing
        // and makes no accuracy claim. See PREREG_2026-08-02 §5 positive control.
        "temporal-sensitivity" => {
            authorize_campaign(CampaignKind::HarnessValidation)?;
            temporal_sensitivity(&args[1..])
        }
        "help" | "-h" | "--help" => {
            print_help();
            Ok(())
        }
        other => Err(format!("unknown command: {other}")),
    }
}

fn print_help() {
    eprintln!(
        "shd-instrument COMMAND\n\n\
         Commands:\n\
           fixture-hashes --events FILE --contract ID --geometry ID\n\
           parity --events FILE --index N --contract ID --geometry ID --weights FILE --out FILE\n\
           init --n-inputs N --hidden N --classes N --seed N --epochs N --n-train N \\\n+                --weights FILE --orders FILE\n\
           train-cell --train-events FILE --test-events FILE --contract ID --geometry ID \\\n+                --weights FILE --orders FILE --epochs N --out FILE\n\
           eval-test --test-events FILE --contract ID --geometry ID --weights FILE --out FILE --eval-test\n\
           speaker-split --events FILE --speakers FILE [--val-speakers a,b]\n\n\
         Optional on parity/init/train-cell:\n\
           --arm ff+fixed|ff+alif|rec+fixed|rec+alif   (default ff+fixed)\n\
           any arm above with a +attn suffix adds the time-axis attention read-out\n\
         Optional on init, attention arms only:\n\
           --seed N          provenance label recorded in the cell (no effect on results)\n\
           --attn-dim N      attention width, even (default 32)\n\
           --attn-layers N   attention blocks (default 1)\n\
           --attn-readout V  default|no-position|qk-norm|no-position+qk-norm\n\
                             |centered-position|centered-position+qk-norm\n\
                             (default: default). Anything but `default` is a\n\
                             different instrument at every width, not a lever;\n\
                             its cells cannot be paired against the corpus.\n\
         Optional on init, recurrent arms only:\n\
           --w-rec-scale F   multiplies the Glorot recurrent draw (default 1.0)\n\
         Optional on train-cell:\n\
           --temporal intact|bin-shuffled|channel-shuffled|reversed\n\
                      |hidden-shuffled|window-shuffled-wN\n\
                      |spike-dropout-pN                        (default intact)\n\
                      hidden-shuffled permutes the hidden train's time axis for\n\
                      the read-out only; it costs a rate arm exactly nothing\n\
                      window-shuffled-wN permutes bins only within disjoint\n\
                      N-bin windows; spike-dropout-pN deletes N% of spikes\n\
                      from a mask frozen before the first epoch\n\
           --temporal-seed N   (required unless --temporal intact)\n\
           --clip-grad-norm F  global-norm clipping of the batch gradient (default: off)\n\
           --clip-sample-grad-norm F  global-norm clipping of each sample gradient,\n\
                               before accumulation (default: off)\n\
           --surrogate-scale F multiplies the surrogate gain (default 1.0 = unchanged)\n\
           --numerics exact|blas  arithmetic of the attention read-out's matrix\n\
                               products (default exact, the registered kernel).\n\
                               blas needs a build with the accelerate feature on\n\
                               macOS and is a different corpus: its cells are\n\
                               never paired against exact ones\n\
           --tau-m MS          membrane time constant (default 10.05, the calibrated\n\
                               value; anything else is a different substrate and\n\
                               its cells are not comparable to the corpus)\n\
           --probe-epochs L    comma-separated 1-indexed epochs at which to write\n\
                               read-out diagnostics (attention arms only)\n\
           --probe-out FILE    where those diagnostics go, one JSON line each\n\
           --probe-max-samples N  evaluation samples each probe reads (default 256)\n\
           --train-speakers FILE  speaker sidecar for the training cache\n\
           --val-speakers a,b     hold every trial from these speakers out of\n\
                               training and report val_accuracy on them. SHD's\n\
                               test split is 81.3% speakers unseen in training,\n\
                               so a random hold-out is not a proxy for it."
    );
}

fn fixture_hashes(args: &[String]) -> Result<(), String> {
    let events = required_path(args, "--events")?;
    let contract = parse_contract(&required(args, "--contract")?)?;
    let geometry = parse_geometry(&required(args, "--geometry")?)?;
    for (index, sample) in read_event_cache(&events, None)?.iter().enumerate() {
        let framed = frame_events(sample, contract, geometry);
        println!("{index}\t{:016x}", framed.fingerprint());
    }
    Ok(())
}

fn parity(args: &[String]) -> Result<(), String> {
    let events = required_path(args, "--events")?;
    let index = parse_usize(&required(args, "--index")?, "--index")?;
    let contract = parse_contract(&required(args, "--contract")?)?;
    let geometry = parse_geometry(&required(args, "--geometry")?)?;
    let out = required_path(args, "--out")?;
    // `ArmWeights::load` dispatches on magic: SHDWGT1 yields ff+fixed with an
    // empty recurrent block, so existing fixtures keep working untouched.
    let weights = ShdArmWeights::load(&required_path(args, "--weights")?)?;
    if let Some(arm) = optional_arm(args)? {
        if arm != weights.arm {
            return Err(format!(
                "--arm {} disagrees with the weight file, which carries {}",
                arm.label(),
                weights.arm.label()
            ));
        }
    }
    let samples = read_event_cache(&events, Some(index + 1))?;
    let sample = samples
        .get(index)
        .ok_or_else(|| format!("fixture index {index} out of range"))?;
    let framed = frame_events(sample, contract, geometry);
    let matched = to_matched(&framed);
    let (forward, gradient) = shd_matched_loss_and_gradient_arm(&weights, &matched)?;
    let mut updated = weights.clone();
    let mut optimizer = ArmAdam::new(&updated);
    optimizer.update(&mut updated, &gradient, 1e-3, 1e-5);
    // `arm`, `grad_w_rec` and `updated_w_rec` are appended, never inserted, so
    // an ff+fixed payload stays a superset-compatible read for existing tools.
    let recurrent_fields = if weights.arm.recurrent {
        format!(
            ",\"grad_w_rec\":{},\"updated_w_rec\":{}",
            json_f32(&gradient.w_rec),
            json_f32(&updated.w_rec)
        )
    } else {
        String::new()
    };
    // Same append-only discipline as `recurrent_fields`.
    let attention_fields = match weights.attention_config() {
        Some(config) => format!(
            ",\"attn_dim\":{},\"attn_layers\":{}",
            config.d_model, config.layers
        ),
        None => String::new(),
    };
    let json = format!(
        "{{\"frame_hash\":\"{:016x}\",\"valid_steps\":{},\"dt_ms\":{:.9},\
         \"loss\":{:.9},\"prediction\":{},\"membrane\":{},\"spikes\":{},\"rates\":{},\
         \"logits\":{},\"grad_w_in\":{},\"grad_w_out\":{},\"grad_b_out\":{},\
         \"updated_w_in\":{},\"updated_w_out\":{},\"updated_b_out\":{},\"arm\":\"{}\"{}{}}}\n",
        framed.fingerprint(),
        framed.valid_steps(),
        framed.dt_ms,
        forward.loss,
        forward.prediction,
        json_f32(&forward.membrane),
        json_f32(&forward.spikes),
        json_f32(&forward.rates),
        json_f32(&forward.logits),
        json_f32(&gradient.base.w_in),
        json_f32(&gradient.base.w_out),
        json_f32(&gradient.base.b_out),
        json_f32(&updated.base.w_in),
        json_f32(&updated.base.w_out),
        json_f32(&updated.base.b_out),
        weights.arm.label(),
        recurrent_fields,
        attention_fields,
    );
    atomic_write(&out, json.as_bytes())
}

fn init(args: &[String]) -> Result<(), String> {
    reject_unknown_flags(args, INIT_FLAGS)?;
    let n_inputs = require_positive(
        parse_usize(&required(args, "--n-inputs")?, "--n-inputs")?,
        "--n-inputs",
    )?;
    let hidden = require_positive(
        parse_usize(&required(args, "--hidden")?, "--hidden")?,
        "--hidden",
    )?;
    let n_classes = require_positive(
        parse_usize(&required(args, "--classes")?, "--classes")?,
        "--classes",
    )?;
    let seed = parse_u64(&required(args, "--seed")?, "--seed")?;
    let epochs = require_positive(
        parse_usize(&required(args, "--epochs")?, "--epochs")?,
        "--epochs",
    )?;
    let n_train = require_positive(
        parse_usize(&required(args, "--n-train")?, "--n-train")?,
        "--n-train",
    )?;
    let weights_path = required_path(args, "--weights")?;
    let orders_path = required_path(args, "--orders")?;
    if let Some(parent) = weights_path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    if let Some(parent) = orders_path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let arm = optional_arm(args)?.unwrap_or(MatchedArm::FF_FIXED);
    let base = ShdMatchedWeights::deterministic(n_inputs, hidden, n_classes, seed);
    if arm == MatchedArm::FF_FIXED {
        // Byte-identical to the shipped writer: existing initialization files
        // must stay reproducible (Gate F).
        base.save(&weights_path)?;
    } else {
        // Recurrent block drawn from the same PortableRng lineage, offset so it
        // cannot alias the readout stream. Glorot, then scaled.
        //
        // `--w-rec-scale` exists because the comment that used to sit here said
        // the registered scale "is set by the G8 pilot, not here" while offering
        // no way to vary it — so the pilot could not be run. It is needed:
        // measured 2026-08-03 at h128/published-2ms, unscaled Glorot gives
        // `rec+fixed` an epoch-1 mean gradient norm of 9.8e12 with a flat loss.
        // See MEASUREMENT_2026-08-03_RECURRENT_ARM_STABILITY.md.
        //
        // The default is 1.0, so every previously generated file is reproduced
        // byte-for-byte and the flag changes nothing unless passed. The draws
        // come from the same stream and are scaled after the fact, so a run at
        // scale s uses the same random lineage as one at scale 1.
        let scale = optional_f32(args, "--w-rec-scale")?.unwrap_or(1.0);
        if !(scale.is_finite() && scale > 0.0) {
            return Err(format!(
                "--w-rec-scale must be finite and positive, got {scale}"
            ));
        }
        let w_rec = if arm.recurrent {
            let mut rng = PortableRng::new(seed ^ 0x5245_4300_0000_0001);
            let limit = (6.0_f32 / (hidden + hidden) as f32).sqrt();
            (0..hidden * hidden)
                .map(|_| rng.uniform(-limit, limit) * scale)
                .collect()
        } else {
            Vec::new()
        };
        if arm.attention {
            // Its own `PortableRng` lineage, so an attention arm's base weights
            // are bit-identical to the same arm without attention at the same
            // seed. Any difference between the two is then the read-out, not a
            // different initialisation.
            let config = AttentionConfig::with_variant(
                optional_usize(args, "--attn-dim")?.unwrap_or(binn_learn::DEFAULT_ATTENTION_DIM),
                optional_usize(args, "--attn-layers")?
                    .unwrap_or(binn_learn::DEFAULT_ATTENTION_LAYERS),
                optional_readout(args)?,
            )?;
            let attn = AttentionParams::deterministic(
                hidden,
                n_classes,
                config,
                seed ^ 0x4154_544E_0000_0000,
            )?;
            ShdArmWeights::new_attentive(base, arm, w_rec, attn)?.save(&weights_path)?;
        } else {
            ShdArmWeights::new(base, arm, w_rec)?.save(&weights_path)?;
        }
    }
    let mut rng = PortableRng::new(seed ^ 0x0D3E_45E5_51D0_0001);
    let mut orders = Vec::with_capacity(epochs);
    for _ in 0..epochs {
        let mut order: Vec<usize> = (0..n_train).collect();
        rng.shuffle(&mut order);
        orders.push(order);
    }
    binn_learn::save_epoch_orders(&orders_path, &orders)
}

/// One sample's evaluation: its index, its per-class logits, and whether those
/// logits were finite.
///
/// Named rather than written inline because `-D clippy::type_complexity`
/// rejects the tuple, and because the shape does not read for itself: the
/// boolean is a finiteness flag decided inside the evaluation closure, not a
/// class label.
type SampleEval = Result<(usize, Vec<f32>, bool), String>;

/// How many samples are in flight at once for the evaluation and probe passes,
/// and the floor for the training chunk.
///
/// Those passes keep only small per-sample results, so a fixed count is enough.
/// Changing it cannot change any result — sub-chunks are consumed in order.
const PARALLEL_CHUNK: usize = 64;

/// Memory the in-flight per-sample training gradients may occupy.
const GRADIENT_BUDGET_BYTES: usize = 256 << 20;

/// Total number of `f32` values in one per-sample gradient.
fn gradient_parameter_count(gradient: &ShdArmGradient) -> usize {
    gradient.base.w_in.len()
        + gradient.base.w_out.len()
        + gradient.base.b_out.len()
        + gradient.w_rec.len()
        + gradient
            .attn
            .as_ref()
            .map_or(0, |attn| attn.iter_all().count())
}

/// How many samples of a training batch are in flight at once.
///
/// The budget, not a fixed count, bounds peak memory: a chunk of 64 against an
/// 18-thread pool leaves the last wave of every chunk part-empty while the main
/// thread reduces alone, so a small gradient (h128 plus attention) is given the
/// whole batch. At h1024 with a recurrent block one gradient is ~4 MB, the
/// budget allows 64, and the floor keeps it there. This is a memory and
/// scheduling knob only: the reduction consumes gradients in batch order for
/// every value of it.
fn training_chunk_len(gradient: &ShdArmGradient, batch_size: usize) -> usize {
    let per_sample_bytes = (gradient_parameter_count(gradient) * 4).max(1);
    (GRADIENT_BUDGET_BYTES / per_sample_bytes)
        .min(batch_size)
        .max(PARALLEL_CHUNK)
}

#[derive(Default)]
struct TrainDiagnostics {
    loss_sum: f64,
    samples: usize,
    gradient_norm_sum: f64,
    update_rms_sum: f64,
    optimizer_steps: usize,
    non_finite_events: usize,
    /// Steps where clipping actually bound. Reported so a clipped run
    /// cannot be mistaken for an unclipped one.
    clipped_steps: usize,
    /// Steps whose norm was non-finite, which clipping cannot rescue.
    unclippable_steps: usize,
    /// Sample gradients where per-sample clipping actually bound. Reported for
    /// the same reason as `clipped_steps`: a clipped run must not be readable
    /// as an unclipped one.
    clipped_samples: usize,
}

/// Positive control for the temporal-information campaign.
///
/// # Why this has to exist
///
/// `PREREG_2026-08-02_SHD_TEMPORAL_INFORMATION` concludes H1 from a *null*:
/// shuffling time does not move accuracy. A null is only interpretable if the
/// measurement could have detected an effect in the first place. Validity gate
/// 5.1 proves the manipulation changes timing and not rate — it says nothing
/// about whether timing ever reaches the loss.
///
/// The failure mode this guards against is concrete. Framing at 2 ms with an
/// `adjacent-sum-5` geometry could attenuate temporal structure before the
/// network sees it. Then every condition scores the same, H1 "passes" as an
/// artifact of the framing, and the same artifact would independently explain
/// the resolution invariance that motivated the campaign. The experiment would
/// be measuring its own preprocessing.
///
/// So: run the forward pass under each condition against the *untrained*
/// registered initialization and measure how far the hidden representation
/// moves. Untrained on purpose — this isolates "can timing reach the loss"
/// from "does the trained model choose to use it", which is the question the
/// campaign itself answers.
///
/// Reads a divergence near zero for `bin-shuffled` as: the pipeline destroys
/// temporal information, and the 24-cell campaign must not be run as designed.
fn temporal_sensitivity(args: &[String]) -> Result<(), String> {
    let test_events = required_path(args, "--test-events")?;
    let contract = parse_contract(&required(args, "--contract")?)?;
    let geometry = parse_geometry(&required(args, "--geometry")?)?;
    let weights_path = required_path(args, "--weights")?;
    let out = required_path(args, "--out")?;
    let samples = require_positive(
        optional_usize(args, "--samples")?.unwrap_or(256),
        "--samples",
    )?;
    let temporal_seed = optional_u64(args, "--temporal-seed")?.unwrap_or(5170001);
    let started = Instant::now();

    let weights = ShdArmWeights::load(&weights_path)?;
    let raw = read_event_cache(&test_events, Some(samples))?;
    if raw.is_empty() {
        return Err("empty test event cache".into());
    }
    // `read_event_cache` clamps silently to what the file holds, so asking for
    // 256 samples of a 100-sample cache returns 100 and nothing says so. Every
    // metric below is a mean over whatever arrived, and a write-up quoting the
    // requested count would then be wrong with no way to notice. Fail loudly
    // instead: a short cache is a setup error, not a smaller experiment.
    if raw.len() < samples {
        return Err(format!(
            "requested {samples} samples but {} holds only {}; refusing to \
             report a mean over a different number than was asked for",
            test_events.display(),
            raw.len(),
        ));
    }
    let framed: Vec<MatchedShdSample> = raw
        .iter()
        .map(|sample| to_matched(&frame_events(sample, contract, geometry)))
        .collect();

    let conditions = TemporalCondition::ALL;
    let arms = conditions.len();
    let mut report = Vec::new();

    // Sample-outer, condition-inner. The `intact` forward is the reference for
    // every condition, so computing it inside the condition loop recomputed it
    // four times per sample — 8 forward passes per sample where 5 suffice.
    //
    // Each condition's accumulators still receive samples in ascending index
    // order, exactly as before, so the reported means are bit-identical.
    let mut audits = vec![TemporalAudit::default(); arms];
    let mut spike_hamming = vec![0.0_f64; arms];
    let mut membrane_rel_l2 = vec![0.0_f64; arms];
    let mut loss_absolute = vec![0.0_f64; arms];
    let mut rate_rel_l1 = vec![0.0_f64; arms];
    let mut prediction_changed = vec![0_usize; arms];
    let mut counted = 0_usize;
    let layout = ShdArmWeightLayout::prepare(&weights);

    for (index, base) in framed.iter().enumerate() {
        let intact = shd_matched_forward_arm_tau(
            &weights,
            &layout,
            base,
            binn_learn::MATCHED_PHYSICAL_TAU_MS,
        )?
        .0;
        for (slot, condition) in conditions.into_iter().enumerate() {
            let (
                audit,
                spike_hamming,
                membrane_rel_l2,
                loss_absolute,
                rate_rel_l1,
                prediction_changed,
            ) = (
                &mut audits[slot],
                &mut spike_hamming[slot],
                &mut membrane_rel_l2[slot],
                &mut loss_absolute[slot],
                &mut rate_rel_l1[slot],
                &mut prediction_changed[slot],
            );
            let mut moved = base.clone();
            // Seed per sample so two samples never share a permutation, matching
            // how the campaign derives its manipulation seeds.
            let audit_one = apply_temporal(
                &mut moved,
                condition,
                temporal_seed.wrapping_add(index as u64),
            )?;
            audit.merge(&audit_one);
            let shifted = shd_matched_forward_arm_tau(
                &weights,
                &layout,
                &moved,
                binn_learn::MATCHED_PHYSICAL_TAU_MS,
            )?
            .0;

            let differing = intact
                .spikes
                .iter()
                .zip(shifted.spikes.iter())
                .filter(|(a, b)| a != b)
                .count();
            *spike_hamming += differing as f64 / intact.spikes.len().max(1) as f64;

            let numerator: f64 = intact
                .membrane
                .iter()
                .zip(shifted.membrane.iter())
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum();
            let denominator: f64 = intact.membrane.iter().map(|a| (*a as f64).powi(2)).sum();
            if denominator > 0.0 {
                *membrane_rel_l2 += (numerator / denominator).sqrt();
            }

            let rate_numerator: f64 = intact
                .rates
                .iter()
                .zip(shifted.rates.iter())
                .map(|(a, b)| (a - b).abs() as f64)
                .sum();
            let rate_denominator: f64 = intact.rates.iter().map(|a| a.abs() as f64).sum();
            if rate_denominator > 0.0 {
                *rate_rel_l1 += rate_numerator / rate_denominator;
            }

            *loss_absolute += (intact.loss - shifted.loss).abs() as f64;
            if intact.prediction != shifted.prediction {
                *prediction_changed += 1;
            }
        }
        counted += 1;
    }

    let n = counted.max(1) as f64;
    for (slot, condition) in conditions.into_iter().enumerate() {
        let audit = &audits[slot];
        report.push(format!(
            "    {{\n      \"condition\": \"{}\",\n      \
             \"mean_spike_hamming\": {:.9},\n      \
             \"mean_membrane_rel_l2\": {:.9},\n      \
             \"mean_rate_rel_l1\": {:.9},\n      \
             \"mean_abs_loss_delta\": {:.9},\n      \
             \"prediction_changed_fraction\": {:.9},\n      \
             \"counts_preserved\": {},\n      \
             \"relocated_fraction\": {:.9}\n    }}",
            condition.label(),
            spike_hamming[slot] / n,
            membrane_rel_l2[slot] / n,
            rate_rel_l1[slot] / n,
            loss_absolute[slot] / n,
            prediction_changed[slot] as f64 / n,
            audit.counts_preserved,
            audit.relocated_fraction,
        ));
    }

    let payload = format!(
        "{{\n  \"schema\": \"shd-temporal-sensitivity-v1\",\n  \
         \"purpose\": \"positive control: does timing reach the hidden representation at all\",\n  \
         \"weights\": \"{}\",\n  \"weights_fingerprint\": \"{:016x}\",\n  \"samples\": {},\n  \
         \"temporal_seed\": {},\n  \"wall_secs\": {:.6},\n  \"conditions\": [\n{}\n  ]\n}}\n",
        weights_path.display(),
        weight_fingerprint(&weights),
        counted_samples(&framed),
        temporal_seed,
        started.elapsed().as_secs_f64(),
        report.join(",\n"),
    );
    fs::write(&out, payload).map_err(|error| error.to_string())?;
    println!("temporal-sensitivity -> {}", out.display());
    Ok(())
}

fn counted_samples(framed: &[MatchedShdSample]) -> usize {
    framed.len()
}

/// Every flag `init` accepts. One owner, so the subcommand and the test that
/// pins the real campaign invocations can never drift apart.
const INIT_FLAGS: &[&str] = &[
    "--n-inputs",
    "--hidden",
    "--classes",
    "--seed",
    "--epochs",
    "--n-train",
    "--weights",
    "--orders",
    "--arm",
    "--attn-dim",
    "--attn-layers",
    "--attn-readout",
    "--w-rec-scale",
];

/// Every flag `train-cell` accepts.
const TRAIN_CELL_FLAGS: &[&str] = &[
    "--train-events",
    "--test-events",
    "--contract",
    "--geometry",
    "--epochs",
    "--weights",
    "--orders",
    "--out",
    "--arm",
    "--surrogate-scale",
    "--clip-grad-norm",
    "--clip-sample-grad-norm",
    "--temporal",
    "--temporal-seed",
    "--seed",
    "--max-train",
    "--max-test",
    "--save-final-weights",
    "--probe-epochs",
    "--probe-out",
    "--probe-max-samples",
    "--train-speakers",
    "--val-speakers",
    "--tau-m",
    "--numerics",
    "--locked-test",
    "--eval-test",
];

/// Every flag `eval-test` accepts.
const EVAL_TEST_FLAGS: &[&str] = &[
    "--test-events",
    "--contract",
    "--geometry",
    "--weights",
    "--out",
    "--arm",
    "--temporal",
    "--temporal-seed",
    "--seed",
    "--max-test",
    "--tau-m",
    "--numerics",
    "--eval-test",
];

/// Boolean flags that take no following value.
const BOOL_FLAGS: &[&str] = &["--locked-test", "--eval-test"];

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|arg| arg == flag)
}

/// `--numerics exact|blas`. Absent means `exact`; present without a value is an
/// error rather than `exact`, because a launcher that asked for `blas` and lost
/// its value to a truncated command line must not get an exact cell back.
fn parse_numerics_flag(args: &[String]) -> Result<Numerics, String> {
    let value = if args.iter().any(|arg| arg == "--numerics") {
        Some(required(args, "--numerics")?)
    } else {
        None
    };
    Numerics::from_flag(value.as_deref())
}

/// The `numerics` fields of a cell record: `,"numerics":"exact"` always, and in
/// blas mode also the OS that supplied the arithmetic, because Accelerate ships
/// with macOS and the same binary can produce different bits after an update.
fn numerics_fields(numerics: Numerics) -> Result<String, String> {
    match numerics {
        Numerics::Exact => Ok(",\"numerics\":\"exact\"".to_string()),
        Numerics::Blas => Ok(format!(
            ",\"numerics\":\"blas\",\"numerics_platform\":\"{}\"",
            numerics_platform()?
        )),
    }
}

#[cfg(all(feature = "accelerate", target_os = "macos"))]
fn numerics_platform() -> Result<String, String> {
    binn_learn::numerics::platform_label()
}

#[cfg(not(all(feature = "accelerate", target_os = "macos")))]
fn numerics_platform() -> Result<String, String> {
    Err(binn_learn::BLAS_UNAVAILABLE.to_string())
}

/// Refuse a flag this subcommand does not understand.
///
/// The parser finds flags by searching for them, so an unrecognised one used to
/// be **silently ignored**. A typo in `--surrogate-scale` or `--attn-dim` would
/// therefore run the cell at the default and emit a result that is wrong but
/// entirely plausible — no panic, no warning, and a cell JSON that looks exactly
/// like a healthy one. That is the "check that cannot fail" shape, applied to
/// the command line.
///
/// Values are skipped by position, so a value that happens to start with `--`
/// (a negative number never does here) is not mistaken for a flag.
fn reject_unknown_flags(args: &[String], allowed: &[&str]) -> Result<(), String> {
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if let Some(stripped) = arg.strip_prefix("--") {
            let full = format!("--{stripped}");
            if !allowed.contains(&full.as_str()) {
                return Err(format!(
                    "unknown flag {arg}; this subcommand accepts: {}",
                    allowed.join(" ")
                ));
            }
            if BOOL_FLAGS.contains(&full.as_str()) {
                index += 1;
            } else {
                index += 2; // flag and its value
            }
        } else {
            index += 1;
        }
    }
    Ok(())
}

fn train_cell(args: &[String]) -> Result<(), String> {
    reject_unknown_flags(args, TRAIN_CELL_FLAGS)?;
    let locked_test = has_flag(args, "--locked-test");
    if has_flag(args, "--eval-test") {
        return Err(
            "--eval-test is blocked during train-cell; finalize validation selection first and \
             run `shd-instrument eval-test --eval-test ...` once on saved weights"
                .into(),
        );
    }
    // Provenance label only — it does NOT touch the computation. The seed that
    // determines the run was consumed by `init`, and the weights format carries
    // no seed, so until now a cell recorded every parameter *except* which seed
    // produced it: the seed lived only in the filename. Every paired statistic
    // in a campaign ("positive in 12 of 12 seeds") depends on that filename
    // being right, and nothing inside the cell could confirm it.
    //
    // Deliberately optional. Omitting it emits byte-identical output to before
    // this flag existed, so Gate F still regresses every recorded cell.
    let provenance_seed = optional_usize(args, "--seed")?;
    // Which arithmetic the attention read-out uses. Absent means `exact`, the
    // registered kernel, and a cell whose only difference is the appended
    // `numerics` field. Resolved first so that an unknown value, or `blas` in a
    // build without Accelerate, fails before a single event is read.
    let numerics = parse_numerics_flag(args)?;
    let numerics_fields = numerics_fields(numerics)?;
    let train_events = required_path(args, "--train-events")?;
    let test_events = if locked_test {
        optional_path(args, "--test-events")?
    } else {
        Some(required_path(args, "--test-events")?)
    };
    let contract = parse_contract(&required(args, "--contract")?)?;
    let geometry = parse_geometry(&required(args, "--geometry")?)?;
    let epochs = require_positive(
        parse_usize(&required(args, "--epochs")?, "--epochs")?,
        "--epochs",
    )?;
    // Absent means no clipping and bit-identical behaviour to before the
    // flag existed. A non-positive or non-finite threshold is rejected
    // rather than silently disabling clipping on a run that asked for it.
    // Multiplies MATCHED_SURROGATE_ALPHA. 1.0 (the default) is bit-identical to
    // before this flag existed; 0.4 gives a peak per-timestep backward gain of
    // exactly 1.0. Registered in
    // AMENDMENT_2026-08-05_SURROGATE_GAIN_FOR_RECURRENT.md, which records that a
    // gradient computed at any other scale is NOT comparable to the 216
    // recorded cells.
    let surrogate_scale = match optional_f32(args, "--surrogate-scale")? {
        None => 1.0_f32,
        Some(value) if value.is_finite() && value > 0.0 => value,
        Some(value) => {
            return Err(format!(
                "--surrogate-scale must be finite and positive, got {value}"
            ))
        }
    };
    let clip_grad_norm = match optional_f32(args, "--clip-grad-norm")? {
        None => None,
        Some(value) if value.is_finite() && value > 0.0 => Some(f64::from(value)),
        Some(value) => {
            return Err(format!(
                "--clip-grad-norm must be finite and positive, got {value}"
            ))
        }
    };
    // Per-sample clipping, and the reason it is separate from `--clip-grad-norm`.
    //
    // `AMENDMENT_2026-08-05_SURROGATE_GAIN_FOR_RECURRENT.md` §1 records batch
    // clipping as "never reached - abort fires on a per-sample gradient,
    // upstream", and the code was never changed to match that finding. The
    // recurrent failure compounds *inside* the per-sample backward: by the time
    // a batch gradient exists, a single sample has already produced non-finite
    // entries and the accumulation loop has returned an error. A threshold that
    // only ever sees the batch therefore cannot bind on the cells it was added
    // for.
    //
    // Clipping each sample before accumulation acts one level lower, where the
    // growth actually happens, and bounds every addend rather than their sum.
    // It does not replace `--clip-grad-norm`: the two compose, and a run may
    // pass both.
    //
    // **Off is bit-identical to before this existed.** With no flag the value
    // is `None`, no branch below is entered, and no arithmetic touches the
    // sample gradient. Gate F over the recorded cells is the binding check, as
    // it was for batch clipping.
    let clip_sample_grad_norm = match optional_f32(args, "--clip-sample-grad-norm")? {
        None => None,
        Some(value) if value.is_finite() && value > 0.0 => Some(f64::from(value)),
        Some(value) => {
            return Err(format!(
                "--clip-sample-grad-norm must be finite and positive, got {value}"
            ))
        }
    };
    // Membrane time constant, in ms. Absent means the calibrated 10.05 and a
    // bit-identical cell -- `the_default_tau_is_bit_identical_to_the_constant_path`
    // is the binding check on that, across every arm.
    //
    // Registered per cell rather than per weight file for the same reason
    // `--surrogate-scale` is: a ladder runs one initialisation at several
    // values, and a file-level field would give each rung a different file and
    // no way to pair them.
    let tau_m = match optional_f32(args, "--tau-m")? {
        None => binn_learn::MATCHED_PHYSICAL_TAU_MS,
        Some(value) if value.is_finite() && value > 0.0 => value,
        Some(value) => return Err(format!("--tau-m must be finite and positive, got {value}")),
    };
    let weights_path = required_path(args, "--weights")?;
    let orders_path = required_path(args, "--orders")?;
    let out = required_path(args, "--out")?;
    let train_limit = optional_usize(args, "--max-train")?;
    let test_limit = optional_usize(args, "--max-test")?;
    // Read-out probing. Both flags absent means no probing and a byte-identical
    // cell; either one alone is an error rather than a silent no-op, because a
    // wave that asked for probes and got none would look exactly like a wave
    // that did not ask.
    let probe_epochs = optional_epoch_list(args, "--probe-epochs", epochs)?;
    let probe_out = optional_path(args, "--probe-out")?;
    let probe_max_samples =
        optional_usize(args, "--probe-max-samples")?.unwrap_or(DEFAULT_PROBE_SAMPLES);
    match (probe_epochs.is_empty(), &probe_out) {
        (true, None) => {}
        (false, Some(_)) => {}
        (true, Some(_)) => {
            return Err("--probe-out needs --probe-epochs; nothing would be written".into())
        }
        (false, None) => {
            return Err("--probe-epochs needs --probe-out; the probes would be discarded".into())
        }
    }
    if probe_max_samples == 0 {
        return Err("--probe-max-samples must be positive".into());
    }
    let started = Instant::now();

    let train_raw = read_event_cache(&train_events, train_limit)?;
    if train_raw.is_empty() {
        return Err("empty train/test event cache".into());
    }
    let test_raw = if locked_test {
        // Under --locked-test, never evaluate or probe &test.
        Vec::new()
    } else {
        let raw = read_event_cache(
            test_events
                .as_ref()
                .ok_or_else(|| "--test-events requires a value".to_string())?,
            test_limit,
        )?;
        if raw.is_empty() {
            return Err("empty train/test event cache".into());
        }
        raw
    };
    let train: Vec<MatchedShdSample> = train_raw
        .iter()
        .map(|sample| to_matched(&frame_events(sample, contract, geometry)))
        .collect();
    // --- speaker-held-out validation split ---------------------------------
    //
    // Split before the manipulation, so a validation sample is manipulated by
    // the same operator the training samples are and under the same seed
    // stream. Splitting afterwards would work too; doing it here keeps the two
    // sets structurally the same object right up to the point they are used
    // differently.
    let (train, validation) = partition_by_speaker(args, &train_events, train)?;
    if locked_test && validation.is_empty() {
        return Err(
            "--locked-test requires --train-speakers and --val-speakers so validation can be \
             evaluated and probed instead of test"
                .into(),
        );
    }
    let test: Vec<MatchedShdSample> = test_raw
        .iter()
        .map(|sample| to_matched(&frame_events(sample, contract, geometry)))
        .collect();
    // --- temporal-information condition (PREREG_2026-08-02_SHD_TEMPORAL_INFORMATION) ---
    let condition = optional_temporal(args)?.unwrap_or(TemporalCondition::Intact);
    let temporal_seed = optional_u64(args, "--temporal-seed")?;
    if !condition.is_identity() && temporal_seed.is_none() {
        return Err(
            "--temporal other than 'intact' requires --temporal-seed for reproducibility".into(),
        );
    }
    let temporal_seed = temporal_seed.unwrap_or(0);
    let mut train = train;
    let mut test = test;
    let mut validation = validation;
    let mut audit = TemporalAudit::default();
    if !condition.is_identity() {
        // Train and test are manipulated with disjoint seed streams so a
        // coincidental shared permutation cannot leak structure between them.
        for (index, sample) in train.iter_mut().enumerate() {
            let per_sample = apply_temporal(
                sample,
                condition,
                temporal_seed ^ 0x1111_0000_0000_0000 ^ index as u64,
            )?;
            audit.merge(&per_sample);
        }
        for (index, sample) in test.iter_mut().enumerate() {
            let per_sample = apply_temporal(
                sample,
                condition,
                temporal_seed ^ 0x2222_0000_0000_0000 ^ index as u64,
            )?;
            audit.merge(&per_sample);
        }
        // A third disjoint stream, for the same reason the first two are
        // disjoint: a permutation shared between the validation and training
        // halves would leak the manipulation's own structure across the split
        // this flag exists to keep clean.
        //
        // Absent a split this loop runs zero times, so a cell without
        // `--val-speakers` draws exactly what it drew before the flag existed.
        for (index, sample) in validation.iter_mut().enumerate() {
            let per_sample = apply_temporal(
                sample,
                condition,
                temporal_seed ^ 0x3333_0000_0000_0000 ^ index as u64,
            )?;
            audit.merge(&per_sample);
        }
        // Prereg gate 5.1 is enforced inside apply_temporal, which errors rather
        // than returning. Everything it cannot see — a manipulation that
        // relocated almost nothing, moved further than its window allows, or
        // deleted at the wrong rate — is checked here against the operator's
        // own registered invariants.
        //
        // This used to be a single `relocated_fraction < 0.5` test, which was
        // exactly right for the four conditions that existed and wrong for both
        // that came after. See `binn_learn::shd_temporal` for why the repair
        // was a per-operator table rather than a wider bound.
        condition.invariants().check(&condition.label(), &audit)?;
    }
    let train = train;
    let test = test;
    let validation = validation;

    let mut weights = ShdArmWeights::load(&weights_path)?;
    // A base arm has no attention block and so nothing for `blas` to change:
    // its cell is byte-identical in both modes, and the record says which mode
    // was asked for either way.
    weights.set_numerics(numerics)?;
    if let Some(arm) = optional_arm(args)? {
        if arm != weights.arm {
            return Err(format!(
                "--arm {} disagrees with the weight file, which carries {}",
                arm.label(),
                weights.arm.label()
            ));
        }
    }
    let orders = load_epoch_orders(&orders_path)?;
    if orders.len() < epochs {
        return Err(format!(
            "order file has {} epochs, requested {epochs}",
            orders.len()
        ));
    }
    if orders
        .iter()
        .take(epochs)
        .any(|order| order.len() != train.len())
    {
        return Err("order file n_train does not match loaded training set".into());
    }

    if !probe_epochs.is_empty() && !weights.arm.attention {
        return Err(format!(
            "--probe-epochs asked for read-out diagnostics on {}, which has no \
             attention block to diagnose",
            weights.arm.label()
        ));
    }
    let mut probe_lines: Vec<String> = Vec::with_capacity(probe_epochs.len());

    let batch_size = 256usize;
    let total_steps = epochs * train.len().div_ceil(batch_size);
    let mut optimizer = ArmAdam::new(&weights);
    let mut diagnostics = TrainDiagnostics::default();
    let mut global_step = 0usize;
    // Convergence telemetry. The completed matrix shows accuracy still rising
    // with width at h512, which leaves open whether 100 epochs is enough or the
    // 0.7151 ceiling is partly an undertraining artefact. Per-epoch traces make
    // that answerable from the cell record instead of by re-running.
    let mut epoch_loss: Vec<f64> = Vec::with_capacity(epochs);
    let mut epoch_gradient_norm: Vec<f64> = Vec::with_capacity(epochs);
    // Max alongside the mean, because the mean alone cannot distinguish the two
    // situations that call for opposite fixes: a gradient that is large on every
    // optimizer step (clip it) versus one that is fine on 31 steps out of 32 and
    // enormous on one (find out what is in that batch). Both produce the same
    // `epoch_mean_gradient_norm`, and `rec+fixed` produces values around 1e12
    // that no other field distinguishes from ordinary poor learning. See
    // MEASUREMENT_2026-08-03_RECURRENT_ARM_STABILITY.md §3.3.
    //
    // Additive: Gate F compares an explicit field list, so recorded cells are
    // unaffected, and the training loop is untouched — this reads a value it
    // was already computing.
    let mut epoch_max_gradient_norm: Vec<f64> = Vec::with_capacity(epochs);
    let mut epoch_max_gradient_step: Vec<f64> = Vec::with_capacity(epochs);
    for (epoch_index, order) in orders.iter().take(epochs).enumerate() {
        let epoch_loss_start = diagnostics.loss_sum;
        let epoch_samples_start = diagnostics.samples;
        let epoch_norm_start = diagnostics.gradient_norm_sum;
        let epoch_steps_start = diagnostics.optimizer_steps;
        let mut epoch_peak_norm = 0.0_f64;
        // Which step held the peak, so the two remaining explanations can be
        // told apart. `order` is reshuffled every epoch, so if the peak is a
        // property of particular *samples* its step index should wander; if it
        // is a warmup transient it should pin to step 0 every epoch.
        let mut epoch_peak_step = 0_usize;
        let mut step_in_epoch = 0_usize;
        // Counter kept explicit rather than via `enumerate`: it is read and
        // reported alongside `global_step`, and this loop is a scientific
        // instrument where an off-by-one would be silent.
        #[allow(clippy::explicit_counter_loop)]
        for batch in order.chunks(batch_size) {
            let mut gradient = ShdArmGradient::zeros_like(&weights);
            // The optimiser mutates weights once per batch, so this layout is
            // valid for every sample gradient below and is rebuilt before the
            // next batch. Previously each sample recopied/transposed the same
            // input matrix (and recurrent matrix when present).
            let weight_layout = ShdArmWeightLayout::prepare(&weights);
            let chunk_len = training_chunk_len(&gradient, batch_size);
            // Per-sample forward/backward runs in parallel; the *accumulation*
            // stays strictly in batch order.
            //
            // This is what lets a cell use more than one core. It is
            // bit-identical to the serial loop it replaces, and that is a
            // property of the reduction, not a hope: `par_iter().collect()` on
            // an indexed parallel iterator preserves order, so `add_assign` sees
            // exactly the addends it saw before, in exactly the same sequence.
            // Float addition is not associative, so anything less than that
            // ordering guarantee would silently change every recorded cell.
            // Gate F over the recorded cells is the binding check, and
            // `parallelism_is_bit_identical_to_serial` pins thread-count
            // independence directly.
            //
            // Chunked rather than one `par_iter` over the whole batch so peak
            // memory is bounded by `GRADIENT_BUDGET_BYTES` rather than by
            // `batch_size` gradients — at h1024 with a recurrent block a single
            // sample gradient is ~4 MB, and 256 of them live at once would be
            // 1 GB per cell with several cells sharing a host. The chunk is
            // adaptive (`training_chunk_len`): a small gradient gets the whole
            // batch so no wave runs part-empty, a large one stays at 64.
            // Chunking cannot perturb the result: sub-chunks are consumed in
            // order too.
            //
            // Only `loss` is carried out of the forward. Keeping the whole
            // `MatchedForward` would hold `membrane` and `spikes`
            // (`t_steps * hidden` each) alive for every in-flight sample.
            accumulate_batch_gradient(
                &weights,
                &weight_layout,
                &train,
                batch,
                chunk_len,
                surrogate_scale,
                tau_m,
                clip_sample_grad_norm,
                global_step,
                &mut diagnostics,
                &mut gradient,
            )?;
            gradient.scale(1.0 / batch.len() as f32);
            let gradient_norm = gradient.l2_norm();
            // Global-norm gradient clipping. **Off unless `--clip-grad-norm` is
            // passed**, and off is bit-identical to before this existed: with no
            // flag, `clip_grad_norm` is `None` and neither the branch below nor
            // `gradient` is touched. That is what keeps Gate F green over the
            // 216 recorded cells, none of which were trained with clipping.
            //
            // Why it exists: `rec+alif` at h512 — the width
            // PREREG_2026-08-02_SHD_BPTT_CEILING_RECALIF registers — produces
            // zero usable cells across three seeds, two aborting on non-finite
            // gradient *entries*. Every other lever was tried and failed:
            // rescaling the recurrent initialisation does not help
            // (non-monotonic across three orders of magnitude, and the scale
            // ranking does not survive reseeding), and the f64 norm fix
            // corrected the *record* without touching the dynamics. Clipping is
            // what remains.
            //
            // `clipped_steps` is counted and reported so a clipped run can
            // never be mistaken for an unclipped one, and so "how often did it
            // bind" is answerable from the cell rather than by re-running.
            // The scale is computed in f64: at h512 the norms reaching this
            // point are ~1e29, and `threshold / norm` in f32 would flush to
            // zero for norms above ~1e38.
            //
            // The rule itself lives in `binn_lab::gradient_clip`, shared with
            // the per-sample site below so the two cannot drift. Behaviour here
            // is unchanged: bind above the threshold, count an unrepresentable
            // norm, touch nothing otherwise. `gradient_norm` above is the
            // **pre-clip** value and stays the one reported.
            if let Some(threshold) = clip_grad_norm {
                match clip_by_global_norm(&mut gradient, threshold) {
                    ClipOutcome::Bound => diagnostics.clipped_steps += 1,
                    // An unrepresentable norm cannot be scaled into range by a
                    // ratio, so clipping cannot rescue this step. Count it and
                    // let the existing non-finite accounting report it.
                    ClipOutcome::NormOverflowed => diagnostics.unclippable_steps += 1,
                    ClipOutcome::Untouched => {}
                }
            }
            let lr = one_cycle_lr(global_step, total_steps, 1e-3, 5e-3);
            let update_rms = optimizer.update(&mut weights, &gradient, lr, 1e-5);
            // `non_finite_events` was declared, read by the pass predicate at
            // the bottom of this function, emitted into every cell — and never
            // incremented anywhere. The predicate's `non_finite_events == 0`
            // clause was therefore vacuous, and cells were written reporting
            // `"mean_gradient_norm":inf` beside `"non_finite_events":0`.
            //
            // The per-sample guard below already hard-errors on a non-finite
            // loss or gradient *entry*. What escaped it is the derived norm:
            // `l2_norm` squares in f32, so entries near 1e19 overflow to
            // infinity while every entry is individually finite. Seed 5170002,
            // `rec+fixed`, scale 1.0 does exactly this. See
            // MEASUREMENT_2026-08-03_RECURRENT_ARM_STABILITY.md.
            if !gradient_norm.is_finite() || !update_rms.is_finite() {
                diagnostics.non_finite_events += 1;
            }
            diagnostics.gradient_norm_sum += f64::from(gradient_norm);
            if f64::from(gradient_norm) > epoch_peak_norm {
                epoch_peak_norm = f64::from(gradient_norm);
                epoch_peak_step = step_in_epoch;
            }
            step_in_epoch += 1;
            diagnostics.update_rms_sum += f64::from(update_rms);
            diagnostics.optimizer_steps += 1;
            global_step += 1;
        }
        epoch_loss.push(
            (diagnostics.loss_sum - epoch_loss_start)
                / (diagnostics.samples - epoch_samples_start).max(1) as f64,
        );
        epoch_gradient_norm.push(
            (diagnostics.gradient_norm_sum - epoch_norm_start)
                / (diagnostics.optimizer_steps - epoch_steps_start).max(1) as f64,
        );
        epoch_max_gradient_norm.push(epoch_peak_norm);
        epoch_max_gradient_step.push(epoch_peak_step as f64);
        // Read-out diagnostics, after the epoch's last optimiser step and
        // before the next epoch's first. `weights` is borrowed immutably here
        // and the probe holds no state, draws no randomness and returns a
        // value, so it cannot perturb the run it observes -- which
        // `probing_does_not_change_the_cell` asserts rather than assumes.
        if probe_epochs.contains(&(epoch_index + 1)) {
            let probe_set = if locked_test { &validation } else { &test };
            let probe = probe_readout(&weights, probe_set, probe_max_samples, tau_m)?;
            probe_lines.push(probe_line(epoch_index + 1, &probe));
        }
    }
    // Convergence summary: fractional loss improvement over the final tenth of
    // training. Near zero means converged; materially negative means the cell
    // was still learning when the budget ran out, and the accuracy it reports
    // is a budget artefact rather than a ceiling.
    let tail = (epochs / 10).max(1);
    let tail_improvement = if epoch_loss.len() > tail {
        let earlier = epoch_loss[epoch_loss.len() - tail - 1];
        let later = epoch_loss[epoch_loss.len() - 1];
        if earlier.abs() > 0.0 {
            (later - earlier) / earlier
        } else {
            // Not computable: the reference epoch loss is exactly zero.
            f64::NAN
        }
    } else {
        // Not computable: fewer epochs than the tail window needs.
        f64::NAN
    };
    // Emitted as `null` when it could not be computed, not as `0.0`. The doc
    // comment above defines near-zero as *converged*, so a fabricated 0.0 was a
    // vote of confidence from a measurement that was never taken — and because
    // the consumer takes `min(tails)`, such a cell could never be the worst and
    // so was structurally incapable of reporting UNDERTRAINED. No archived cell
    // carries the fabricated value, so this changes no existing record.
    let tail_improvement = json_scalar(tail_improvement);
    // Optional, and deliberately after every training step: persisting the
    // trained weights lets diagnostics such as `temporal-sensitivity` run
    // against a trained network instead of only the initialization. It writes a
    // file and touches nothing the training loop reads, so cells stay
    // bit-reproducible with or without the flag.
    if let Some(path) = optional_path(args, "--save-final-weights")? {
        weights.save(&path)?;
    }
    // Written before the cell, and separately from it. A probe file is a
    // diagnostic and the cell is the result; emitting them into one artefact
    // would put a field the analysers do not read beside the fields they do,
    // and would make the cell's shape depend on whether probing was on.
    if let Some(path) = probe_out {
        atomic_write(&path, probe_lines.concat().as_bytes())?;
    }
    let (evaluation, validation_accuracy) = if locked_test {
        // Under --locked-test, skip evaluate(&weights, &test, tau_m) entirely
        // and evaluate only &validation. Test accuracy is refused/omitted.
        let val_eval = evaluate(&weights, &validation, tau_m)?;
        let val_acc = val_eval.accuracy;
        (val_eval, Some(val_acc))
    } else {
        let test_eval = evaluate(&weights, &test, tau_m)?;
        // Reported beside the test number, never in place of it. The point of a
        // speaker-held-out split is to have somewhere to select on that is not the
        // test set; hiding the test number would make that impossible to check, and
        // replacing it would silently redefine `accuracy` for every consumer.
        let val_acc = if validation.is_empty() {
            None
        } else {
            Some(evaluate(&weights, &validation, tau_m)?.accuracy)
        };
        (test_eval, val_acc)
    };
    let scientific = evaluation.accuracy >= 0.80
        && evaluation.classes_predicted == weights.base.n_classes
        && evaluation.majority_prediction < 0.30
        && evaluation.silent_fraction <= 0.95
        && evaluation.saturated_fraction <= 0.05
        && diagnostics.non_finite_events == 0
        // A forward that produced NaN or infinite logits cannot have produced a
        // meaningful accuracy, and `non_finite_events` above does not see it:
        // it counts gradient and update excursions during TRAINING.
        && evaluation.non_finite_forward == 0;
    // Appended, never inserted, and absent for the four base arms, so Gate F's
    // explicit `COMPARED_FIELDS` list and every recorded cell are unaffected.
    // Present when the arm is attentive so that a cell can never be read as a
    // plain arm, or compared against one, without the width and depth in hand.
    let provenance_fields = match provenance_seed {
        Some(seed) => format!(",\"seed\":{seed}"),
        None => String::new(),
    };
    // Absent for every cell that did not ask for a split, so Gate F's explicit
    // field list and all 784 recorded cells are unaffected.
    let validation_fields = match validation_accuracy {
        Some(accuracy) => format!(
            ",\"n_val\":{},\"val_accuracy\":{accuracy:.9},\"val_speakers\":\"{}\"",
            validation.len(),
            optional_flag_value(args, "--val-speakers").unwrap_or_default()
        ),
        None => String::new(),
    };
    let locked_fields = if locked_test {
        if !condition.is_identity() {
            format!(",\"test_locked\":true,\"temporal_seed\":{temporal_seed}")
        } else {
            ",\"test_locked\":true".to_string()
        }
    } else {
        String::new()
    };
    let accuracy_field = if locked_test {
        String::new()
    } else {
        format!("\"accuracy\":{:.9},", evaluation.accuracy)
    };
    let attention_fields = match weights.attention_config() {
        Some(config) => {
            // The variant is appended and is `"default"` for every recorded
            // cell, so Gate F's explicit field list and every archived record
            // are unaffected. It is emitted unconditionally rather than only
            // for non-default arms: a reader must be able to tell "this cell
            // ran the registered read-out" from "this cell was produced before
            // variants existed", and an absent field says neither.
            format!(
                ",\"attn_dim\":{},\"attn_layers\":{},\"attn_readout\":\"{}\"",
                config.d_model,
                config.layers,
                readout_label(config.variant)
            )
        }
        None => String::new(),
    };
    let emitted = unix_seconds();
    let result = format!(
        "{{\"schema\":\"shd-cal-cell-v1\",\"backend\":\"rust\",\"arm\":\"{}\",\"contract\":\"{}\",\
         \"geometry\":\"{}\",\"hidden\":{},\"epochs\":{},\"n_train\":{},\"n_test\":{},\
         {}\"classes_predicted\":{},\"majority_prediction\":{:.9},\
         \"mean_firing_rate\":{:.9},\"silent_fraction\":{:.9},\"saturated_fraction\":{:.9},\
         \"mean_loss\":{},\"mean_gradient_norm\":{},\"mean_update_rms\":{},\
         \"non_finite_events\":{},\"non_finite_forward\":{},\"surrogate_scale\":{:.9},\"clip_grad_norm\":{},\"clipped_steps\":{},\"unclippable_steps\":{},\"clip_sample_grad_norm\":{},\"clipped_samples\":{},\"temporal_condition\":\"{}\",\"temporal_audit\":{{\"samples\":{},\"counts_preserved\":{},\"relocated_fraction\":{:.9},\"mean_bin_displacement\":{:.9},\"occupied_bins_before\":{:.9},\"occupied_bins_after\":{:.9},\"max_bin_displacement\":{:.9},\"mean_steps\":{:.9},\"count_before\":{:.1},\"count_after\":{:.1},\"hidden_permutation_relocated\":{:.9}}},\"epoch_mean_loss\":{},\"epoch_mean_gradient_norm\":{},\"epoch_max_gradient_norm\":{},\"epoch_max_gradient_step\":{},\"tail_loss_improvement\":{},\"mechanical_status\":\"COMPLETE\",\
         \"scientific_status\":\"{}\",\"wall_secs\":{:.6},\"emitted_unix_s\":{},\"emitted_utc\":\"{}\",\"tau_m\":{:.9}{}{}{}{}{}}}\n",
        weights.arm.label(),
        contract.id(),
        geometry.id(),
        weights.base.hidden,
        epochs,
        train.len(),
        test.len(),
        accuracy_field,
        evaluation.classes_predicted,
        evaluation.majority_prediction,
        evaluation.mean_firing_rate,
        evaluation.silent_fraction,
        evaluation.saturated_fraction,
        json_scalar(diagnostics.loss_sum / diagnostics.samples.max(1) as f64),
        json_scalar(diagnostics.gradient_norm_sum / diagnostics.optimizer_steps.max(1) as f64),
        json_scalar(diagnostics.update_rms_sum / diagnostics.optimizer_steps.max(1) as f64),
        diagnostics.non_finite_events,
        evaluation.non_finite_forward,
        surrogate_scale,
        clip_grad_norm.map_or("null".to_string(), |v| format!("{v:.9}")),
        diagnostics.clipped_steps,
        diagnostics.unclippable_steps,
        clip_sample_grad_norm.map_or("null".to_string(), |v| format!("{v:.9}")),
        diagnostics.clipped_samples,
        condition.label(),
        audit.samples,
        audit.counts_preserved,
        audit.relocated_fraction,
        audit.mean_bin_displacement,
        audit.occupied_bins_before,
        audit.occupied_bins_after,
        // Appended inside `temporal_audit`, never inserted. Gate F compares an
        // explicit top-level field list that does not include this object, and
        // every consumer reads it by key, so recorded cells are unaffected.
        audit.max_bin_displacement,
        audit.mean_steps,
        audit.count_before,
        audit.count_after,
        audit.hidden_permutation_relocated,
        json_f64(&epoch_loss),
        json_f64(&epoch_gradient_norm),
        json_f64(&epoch_max_gradient_norm),
        json_f64(&epoch_max_gradient_step),
        tail_improvement,
        if locked_test {
            "LOCKED_TEST"
        } else if scientific {
            "CELL_PASS"
        } else {
            "CELL_FAIL"
        },
        started.elapsed().as_secs_f64(),
        // WHEN the cell was produced. `wall_secs` above is a duration and says
        // nothing about when, so until these two existed the ordering that
        // carries the campaign's epistemic weight - rule registered before data
        // - could not be checked from the artefact at all, only from S3 upload
        // times and git. Never a measurement: it differs on every run by
        // construction and is excluded from Gate F's explicit field list, which
        // `binn-lab/tests/timestamp_is_not_compared.rs` pins.
        emitted,
        iso8601_utc(emitted),
        // Appended, never inserted, and emitted unconditionally: a reader must
        // be able to tell "this cell ran at the calibrated membrane" from "this
        // cell predates the flag", and an absent field says neither. Gate F
        // compares an explicit field list by key, so neither the addition nor
        // its position touches a recorded cell.
        tau_m,
        attention_fields,
        provenance_fields,
        validation_fields,
        // Appended after everything else and emitted unconditionally, so a
        // reader can tell an exact cell from one that predates the flag only by
        // the field being absent, and absent means exact.
        numerics_fields,
        locked_fields,
    );
    atomic_write(&out, result.as_bytes())
}

/// Single-pass locked test evaluation on persisted trained weights.
///
/// Requires explicit `--eval-test` sign-off and refuses to overwrite an
/// existing `--out` file so `&test` can be scored at most once per finalized
/// checkpoint.
fn eval_test(args: &[String]) -> Result<(), String> {
    reject_unknown_flags(args, EVAL_TEST_FLAGS)?;
    if !has_flag(args, "--eval-test") {
        return Err(
            "eval-test requires explicit --eval-test confirmation after validation selection is \
             finalized"
                .into(),
        );
    }
    let provenance_seed = optional_usize(args, "--seed")?;
    let numerics = parse_numerics_flag(args)?;
    let numerics_fields = numerics_fields(numerics)?;
    let test_events = required_path(args, "--test-events")?;
    let contract = parse_contract(&required(args, "--contract")?)?;
    let geometry = parse_geometry(&required(args, "--geometry")?)?;
    let weights_path = required_path(args, "--weights")?;
    let out = required_path(args, "--out")?;
    if out.exists() {
        return Err(format!(
            "refusing to score &test more than once: {} already exists",
            out.display()
        ));
    }
    let test_limit = optional_usize(args, "--max-test")?;
    let tau_m = match optional_f32(args, "--tau-m")? {
        None => binn_learn::MATCHED_PHYSICAL_TAU_MS,
        Some(value) if value.is_finite() && value > 0.0 => value,
        Some(value) => return Err(format!("--tau-m must be finite and positive, got {value}")),
    };
    let condition = optional_temporal(args)?.unwrap_or(TemporalCondition::Intact);
    let temporal_seed = optional_u64(args, "--temporal-seed")?;
    if !condition.is_identity() && temporal_seed.is_none() {
        return Err(
            "--temporal other than 'intact' requires --temporal-seed for reproducibility".into(),
        );
    }
    let temporal_seed = temporal_seed.unwrap_or(0);
    let started = Instant::now();

    let test_raw = read_event_cache(&test_events, test_limit)?;
    if test_raw.is_empty() {
        return Err("empty test event cache".into());
    }
    let mut test: Vec<MatchedShdSample> = test_raw
        .iter()
        .map(|sample| to_matched(&frame_events(sample, contract, geometry)))
        .collect();
    let mut audit = TemporalAudit::default();
    if !condition.is_identity() {
        for (index, sample) in test.iter_mut().enumerate() {
            let per_sample = apply_temporal(
                sample,
                condition,
                temporal_seed ^ 0x2222_0000_0000_0000 ^ index as u64,
            )?;
            audit.merge(&per_sample);
        }
        condition.invariants().check(&condition.label(), &audit)?;
    }

    let mut weights = ShdArmWeights::load(&weights_path)?;
    weights.set_numerics(numerics)?;
    if let Some(arm) = optional_arm(args)? {
        if arm != weights.arm {
            return Err(format!(
                "--arm {} disagrees with the weight file, which carries {}",
                arm.label(),
                weights.arm.label()
            ));
        }
    }
    let evaluation = evaluate(&weights, &test, tau_m)?;
    let attention_fields = match weights.attention_config() {
        Some(config) => format!(
            ",\"attn_dim\":{},\"attn_layers\":{},\"attn_readout\":\"{}\"",
            config.d_model,
            config.layers,
            readout_label(config.variant)
        ),
        None => String::new(),
    };
    let provenance_fields = match provenance_seed {
        Some(seed) => format!(",\"seed\":{seed}"),
        None => String::new(),
    };
    let temporal_seed_field = if !condition.is_identity() {
        format!(",\"temporal_seed\":{temporal_seed}")
    } else {
        String::new()
    };
    let emitted = unix_seconds();
    let result = format!(
        "{{\"schema\":\"shd-eval-test-v1\",\"backend\":\"rust\",\"arm\":\"{}\",\"contract\":\"{}\",\
         \"geometry\":\"{}\",\"hidden\":{},\"n_test\":{},\"accuracy\":{:.9},\
         \"classes_predicted\":{},\"majority_prediction\":{:.9},\"mean_firing_rate\":{:.9},\
         \"silent_fraction\":{:.9},\"saturated_fraction\":{:.9},\"non_finite_forward\":{},\
         \"temporal_condition\":\"{}\",\"mechanical_status\":\"COMPLETE\",\
         \"wall_secs\":{:.6},\"emitted_unix_s\":{},\"emitted_utc\":\"{}\",\"tau_m\":{:.9}{}{}{}{}}}\n",
        weights.arm.label(),
        contract.id(),
        geometry.id(),
        weights.base.hidden,
        test.len(),
        evaluation.accuracy,
        evaluation.classes_predicted,
        evaluation.majority_prediction,
        evaluation.mean_firing_rate,
        evaluation.silent_fraction,
        evaluation.saturated_fraction,
        evaluation.non_finite_forward,
        condition.label(),
        started.elapsed().as_secs_f64(),
        emitted,
        iso8601_utc(emitted),
        tau_m,
        attention_fields,
        provenance_fields,
        temporal_seed_field,
        numerics_fields,
    );
    atomic_write(&out, result.as_bytes())
}

/// Split the framed training set into train and validation **by speaker**.
///
/// `--train-speakers FILE --val-speakers 6,7` holds every trial from speakers 6
/// and 7 out of training and evaluates on them separately. Both flags absent
/// returns the input untouched and an empty validation set, which is what every
/// recorded cell did.
///
/// # Why not a random hold-out
///
/// SHD's official test split is not a random sample of the corpus. Speakers 4
/// and 5 appear **only** in test and account for 1,840 of its 2,264 trials —
/// 81.3% — the remaining 18.7% being held-out trials from the ten speakers that
/// are also in train. (Measured from `data/shd/shd_test.h5`'s `extra/speaker`;
/// the ten training speakers are 0-3 and 6-11.)
///
/// A validation split drawn at random from train therefore contains **zero**
/// unseen speakers, while the set it is standing in for is 81% unseen speakers.
/// Every trial in it comes from a speaker the network has thousands of other
/// trials from. Selecting anything on such a split — an epoch, a read-out
/// variant, a hyperparameter — reads a number that is systematically optimistic
/// about the one thing the test set mostly measures, and the optimism grows
/// with exactly the speaker-specific overfitting the split was supposed to
/// detect.
///
/// # What this still does not reproduce
///
/// Holding out whole speakers gives a validation set that is 100% unseen
/// speaker against the test set's 81.3%. The 18.7% tail — held-out trials from
/// seen speakers — has no counterpart here, so this split is *harder* than the
/// test set rather than matched to it. That is the safe direction and it is
/// stated rather than corrected, because correcting it would need a second
/// selection mechanism with its own seed and its own argument for why it does
/// not leak.
fn partition_by_speaker(
    args: &[String],
    train_events: &Path,
    train: Vec<MatchedShdSample>,
) -> Result<(Vec<MatchedShdSample>, Vec<MatchedShdSample>), String> {
    let sidecar = optional_path(args, "--train-speakers")?;
    let requested = optional_flag_value(args, "--val-speakers");
    let (sidecar, requested) = match (sidecar, requested) {
        (None, None) => return Ok((train, Vec::new())),
        (Some(path), Some(value)) => (path, value),
        // Half a request. Either half alone would run a cell that looks exactly
        // like one with a speaker split and has none.
        (Some(_), None) => {
            return Err("--train-speakers needs --val-speakers; nothing would be held out".into())
        }
        (None, Some(_)) => {
            return Err("--val-speakers needs --train-speakers to know who is who".into())
        }
    };

    let speakers = read_speaker_sidecar(&sidecar)?;
    let declared = read_event_cache_count(train_events)?;
    if speakers.len() != declared {
        return Err(format!(
            "{} carries {} speakers and {} declares {declared} samples; the sidecar is \
             positional and cannot be matched to a cache of a different length",
            sidecar.display(),
            speakers.len(),
            train_events.display()
        ));
    }
    if train.len() > speakers.len() {
        return Err(format!(
            "loaded {} training samples against {} speakers",
            train.len(),
            speakers.len()
        ));
    }

    let mut held_out: Vec<u16> = Vec::new();
    for piece in requested.split(',') {
        let piece = piece.trim();
        let speaker: u16 = piece
            .parse()
            .map_err(|_| format!("--val-speakers takes integer ids, got {piece:?}"))?;
        if !speakers.contains(&speaker) {
            return Err(format!(
                "--val-speakers names speaker {speaker}, who has no trials in {}",
                train_events.display()
            ));
        }
        if !held_out.contains(&speaker) {
            held_out.push(speaker);
        }
    }
    if held_out.is_empty() {
        return Err("--val-speakers was given no speakers".into());
    }
    let distinct: Vec<u16> = {
        let mut all = speakers.clone();
        all.sort_unstable();
        all.dedup();
        all
    };
    if held_out.len() >= distinct.len() {
        return Err(format!(
            "--val-speakers holds out all {} speakers; there would be nothing to train on",
            distinct.len()
        ));
    }

    // Order within each half is the cache's order, so the epoch-order file that
    // `init` generated over `0..n_train` indexes the training half in a
    // reproducible way. It has to be told the post-split size: `train-cell`
    // already refuses an order file whose length disagrees, and the
    // `speaker-split` subcommand exists so a plan can get that number without
    // guessing.
    let mut kept = Vec::with_capacity(train.len());
    let mut validation = Vec::new();
    for (index, sample) in train.into_iter().enumerate() {
        if held_out.contains(&speakers[index]) {
            validation.push(sample);
        } else {
            kept.push(sample);
        }
    }
    if kept.is_empty() {
        return Err("the speaker split left no training samples".into());
    }
    Ok((kept, validation))
}

/// Report the speaker inventory of an event cache and the sizes a split gives.
///
/// A plan needs the post-split `--n-train` before `init` can generate an order
/// file of the right length, and computing it by hand from the h5 is exactly
/// the kind of number that ends up right in the plan and wrong in the run.
fn speaker_split(args: &[String]) -> Result<(), String> {
    reject_unknown_flags(args, SPEAKER_SPLIT_FLAGS)?;
    let events = required_path(args, "--events")?;
    let sidecar = required_path(args, "--speakers")?;
    let speakers = read_speaker_sidecar(&sidecar)?;
    let declared = read_event_cache_count(&events)?;
    if speakers.len() != declared {
        return Err(format!(
            "{} carries {} speakers and {} declares {declared} samples",
            sidecar.display(),
            speakers.len(),
            events.display()
        ));
    }
    let mut inventory: Vec<(u16, usize)> = Vec::new();
    for &speaker in &speakers {
        match inventory.iter_mut().find(|(id, _)| *id == speaker) {
            Some((_, count)) => *count += 1,
            None => inventory.push((speaker, 1)),
        }
    }
    inventory.sort_unstable_by_key(|&(id, _)| id);
    let held: Vec<u16> = match optional_flag_value(args, "--val-speakers") {
        Some(value) => {
            let mut chosen = Vec::new();
            for piece in value.split(',') {
                chosen.push(
                    piece
                        .trim()
                        .parse::<u16>()
                        .map_err(|_| format!("--val-speakers takes integer ids, got {piece:?}"))?,
                );
            }
            chosen
        }
        None => Vec::new(),
    };
    let validation: usize = inventory
        .iter()
        .filter(|(id, _)| held.contains(id))
        .map(|&(_, count)| count)
        .sum();
    let entries: Vec<String> = inventory
        .iter()
        .map(|&(id, count)| format!("{{\"speaker\":{id},\"samples\":{count}}}"))
        .collect();
    println!(
        "{{\"schema\":\"shd-speaker-split-v1\",\"events\":\"{}\",\"samples\":{},\
         \"inventory\":[{}],\"val_speakers\":[{}],\"n_val\":{validation},\"n_train\":{}}}",
        events.display(),
        speakers.len(),
        entries.join(","),
        held.iter()
            .map(u16::to_string)
            .collect::<Vec<_>>()
            .join(","),
        speakers.len() - validation,
    );
    Ok(())
}

/// Every flag `speaker-split` accepts.
const SPEAKER_SPLIT_FLAGS: &[&str] = &["--events", "--speakers", "--val-speakers"];

/// The value following `flag`, if the flag is present.
fn optional_flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|value| value == flag)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

/// How many evaluation samples a probe reads unless told otherwise.
///
/// The probe runs a second attention forward per sample and holds a
/// `[t_steps, t_steps]` weight matrix per layer while it does — 512 KB per
/// layer at the anchor's 358 bins. 256 samples is 3% of the evaluation set,
/// enough that a mean row entropy is not noise, and bounded so a probed cell
/// does not become a differently-shaped experiment from an unprobed one.
const DEFAULT_PROBE_SAMPLES: usize = 256;

/// Read-out diagnostics over the first `limit` evaluation samples.
///
/// Deliberately the *first* `limit` and not a random subset: a random subset
/// would need a stream, and a stream drawn here would be one more thing that
/// has to be proved not to touch the run. The evaluation set's order is fixed
/// by the event cache, so this is reproducible without drawing anything.
///
/// Accumulation is chunked-parallel with in-order folding, exactly as
/// `evaluate` is, because `AttentionProbe::merge` weights floating-point means
/// and would otherwise depend on thread count.
fn probe_readout(
    weights: &ShdArmWeights,
    samples: &[MatchedShdSample],
    limit: usize,
    tau_m: f32,
) -> Result<AttentionProbe, String> {
    if weights.attn.is_none() {
        return Err("probe asked for an arm with no attention block".to_string());
    }
    let layout = ShdArmWeightLayout::prepare(weights);
    let probed = &samples[..limit.min(samples.len())];
    let mut total = AttentionProbe::default();
    for chunk in probed.chunks(PARALLEL_CHUNK) {
        let computed: Vec<Result<AttentionProbe, String>> = chunk
            .par_iter()
            .map(|sample| {
                let (_, cache) = shd_matched_forward_arm_tau(weights, &layout, sample, tau_m)?;
                let cache = cache
                    .ok_or_else(|| "probe asked for an arm with no attention block".to_string())?;
                Ok(AttentionProbe::observe(&cache))
            })
            .collect();
        for outcome in computed {
            total.merge(&outcome?);
        }
    }
    Ok(total)
}

/// One JSON line per probed epoch.
fn probe_line(epoch: usize, probe: &AttentionProbe) -> String {
    format!(
        "{{\"schema\":\"shd-readout-probe-v1\",\"epoch\":{epoch},\"samples\":{},\
         \"mean_t_steps\":{},\"residual_norm\":{},\
         \"normalised_entropy\":{},\"min_normalised_entropy\":{},\"max_weight\":{},\
         \"saturated_rows\":{},\"score_range\":{},\"q_norm\":{},\"k_norm\":{},\
         \"score_bound\":{}}}\n",
        probe.samples,
        // Guarded, like every vector below and unlike the first version of this
        // line. `{:.9}` renders a non-finite f64 as the bare token `inf`, which
        // is not valid JSON — and a non-finite residual is not a hypothetical
        // here: this probe exists to observe an arm whose forward is known to
        // go non-finite (`non_finite_forward` was added for exactly that arm).
        // Unguarded, the probe would have written an unparseable file precisely
        // on the cells it was built to explain.
        json_scalar(probe.mean_t_steps),
        json_scalar(probe.residual_norm),
        json_f64(&probe.normalised_entropy),
        json_f64(&probe.min_normalised_entropy),
        json_f64(&probe.max_weight),
        json_f64(&probe.saturated_rows),
        json_f64(&probe.score_range),
        json_f64(&probe.q_norm),
        json_f64(&probe.k_norm),
        json_f64(&probe.score_bound),
    )
}

/// `--probe-epochs 1,10,100` — 1-indexed, deduplicated, sorted.
///
/// Every entry must name an epoch the run will actually reach. A probe list
/// containing epoch 400 on a 100-epoch cell is a plan error, and silently
/// producing three probes where the plan expected four is exactly the failure
/// this campaign keeps finding: a check that could not run reported as one that
/// ran and passed.
fn optional_epoch_list(args: &[String], flag: &str, epochs: usize) -> Result<Vec<usize>, String> {
    let Some(index) = args.iter().position(|value| value == flag) else {
        return Ok(Vec::new());
    };
    let raw = args
        .get(index + 1)
        .ok_or_else(|| format!("{flag} requires a value"))?;
    let mut chosen = Vec::new();
    for piece in raw.split(',') {
        let epoch = parse_usize(piece.trim(), flag)?;
        if epoch == 0 || epoch > epochs {
            return Err(format!(
                "{flag} names epoch {epoch}, outside the 1..={epochs} this cell runs"
            ));
        }
        if !chosen.contains(&epoch) {
            chosen.push(epoch);
        }
    }
    if chosen.is_empty() {
        return Err(format!("{flag} was given no epochs"));
    }
    chosen.sort_unstable();
    Ok(chosen)
}

/// Run one batch's per-sample forward/backward in sub-chunks of `chunk_len`
/// samples and fold the gradients into `gradient` strictly in batch order.
///
/// `chunk_len` is a parameter so a test can pin that it is only a memory knob:
/// sub-chunks are consumed in order, so no choice of it can change a bit.
#[allow(clippy::too_many_arguments)]
fn accumulate_batch_gradient(
    weights: &ShdArmWeights,
    weight_layout: &ShdArmWeightLayout,
    train: &[MatchedShdSample],
    batch: &[usize],
    chunk_len: usize,
    surrogate_scale: f32,
    tau_m: f32,
    clip_sample_grad_norm: Option<f64>,
    global_step: usize,
    diagnostics: &mut TrainDiagnostics,
    gradient: &mut ShdArmGradient,
) -> Result<(), String> {
    for chunk in batch.chunks(chunk_len) {
        let computed = ordered_sample_gradients(
            weights,
            weight_layout,
            train,
            chunk,
            surrogate_scale,
            tau_m,
            clip_sample_grad_norm,
        );
        // Everything below is the per-sample bookkeeping, in batch order and
        // serial: it is a handful of scalar updates. The expensive parts - the
        // finite scan, the norm and the clip scale - already ran inside the
        // parallel map, on each sample's own gradient, which they never read
        // across. On the first failure the samples before it are still folded
        // (as the one-at-a-time loop had already done) before the error leaves.
        let mut accepted: Vec<ShdArmGradient> = Vec::with_capacity(computed.len());
        let mut failure = None;
        for outcome in computed {
            let sample = match outcome {
                Ok(sample) => sample,
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            };
            diagnostics.loss_sum += f64::from(sample.loss);
            diagnostics.samples += 1;
            if !sample.finite {
                failure = Some(format!(
                    "non-finite training value at optimizer step {global_step}"
                ));
                break;
            }
            // Per-sample clipping. Placed after the finite check and
            // before accumulation: scaling by `threshold / norm` cannot
            // rescue a gradient that already holds inf or NaN, so the
            // hard error stays as the last line of defence and this
            // bounds the growth that would otherwise reach it.
            match sample.clip {
                Some(ClipOutcome::Bound) => diagnostics.clipped_samples += 1,
                Some(ClipOutcome::Untouched) | None => {}
                // Every entry is finite - checked above - but their
                // sum of squares overflowed. `threshold / inf` is
                // zero, so scaling here would silently delete the
                // sample from the batch and leave a cell that looks
                // trained. Refuse instead, and name the case.
                //
                // Deliberately not counted into a cell field: this
                // branch returns, so no cell is ever emitted and any
                // such field would be a constant zero masquerading
                // as evidence. The failure log is the record.
                Some(ClipOutcome::NormOverflowed) => {
                    failure = Some(format!(
                        "sample gradient norm overflowed with all entries finite \
                         at optimizer step {global_step}; per-sample clipping \
                         cannot scale it and will not drop it"
                    ));
                    break;
                }
            }
            accepted.push(sample.gradient);
        }
        fold_sample_gradients(gradient, &accepted);
        if let Some(error) = failure {
            return Err(error);
        }
    }
    Ok(())
}

/// Elements of one parameter vector folded by one parallel task. Only a work
/// granule: each element's sum over the samples is the same whatever it is.
const FOLD_RANGE: usize = 2048;

/// Every parameter vector of a gradient, as the flat slices `add_assign` zips.
fn gradient_slices(gradient: &ShdArmGradient) -> Vec<&[f32]> {
    let mut slices: Vec<&[f32]> = vec![
        &gradient.base.w_in,
        &gradient.base.w_out,
        &gradient.base.b_out,
        &gradient.w_rec,
    ];
    if let Some(attn) = &gradient.attn {
        slices.push(&attn.w_e);
        for block in &attn.blocks {
            slices.extend([&block.w_q[..], &block.w_k, &block.w_v, &block.w_o]);
        }
        slices.push(&attn.w_a);
    }
    slices
}

/// [`gradient_slices`], mutably. The same vectors in the same order.
fn gradient_slices_mut(gradient: &mut ShdArmGradient) -> Vec<&mut [f32]> {
    let mut slices: Vec<&mut [f32]> = vec![
        &mut gradient.base.w_in,
        &mut gradient.base.w_out,
        &mut gradient.base.b_out,
        &mut gradient.w_rec,
    ];
    if let Some(attn) = &mut gradient.attn {
        slices.push(&mut attn.w_e);
        for block in &mut attn.blocks {
            slices.extend([
                &mut block.w_q[..],
                &mut block.w_k,
                &mut block.w_v,
                &mut block.w_o,
            ]);
        }
        slices.push(&mut attn.w_a);
    }
    slices
}

/// `gradient += sample` for each sample in order - bit-identical to calling
/// `gradient.add_assign(sample)` one sample at a time.
///
/// Every element of the result is `((g + s_0) + s_1) + ...`, one `f32` add per
/// sample in batch order, and no element depends on any other. So the work is
/// split across parameter *ranges* rather than across samples: each task owns a
/// disjoint range of one vector and runs the whole sample sequence over it, which
/// leaves each element's addition sequence exactly as it was while the
/// otherwise serial fold uses every core. The inner loop is a plain elementwise
/// add that the compiler vectorises without reordering anything.
fn fold_sample_gradients(gradient: &mut ShdArmGradient, samples: &[ShdArmGradient]) {
    fold_sample_gradients_in_ranges(gradient, samples, FOLD_RANGE);
}

/// [`fold_sample_gradients`] with the range length a parameter, so a test can
/// pin that it is only a work granule.
fn fold_sample_gradients_in_ranges(
    gradient: &mut ShdArmGradient,
    samples: &[ShdArmGradient],
    range_len: usize,
) {
    assert!(range_len > 0, "a fold range must hold at least one element");
    if samples.is_empty() {
        return;
    }
    let sources: Vec<Vec<&[f32]>> = samples.iter().map(gradient_slices).collect();
    for (index, target) in gradient_slices_mut(gradient).into_iter().enumerate() {
        target
            .par_chunks_mut(range_len)
            .enumerate()
            .for_each(|(range, chunk)| {
                let from = range * range_len;
                for source in &sources {
                    // A sample missing this vector (an attention block on one
                    // side only) adds nothing, as `add_assign`'s `if let` did;
                    // `zip` stops at the shorter side, as its loops did.
                    let Some(values) = source.get(index) else {
                        continue;
                    };
                    let values = values.get(from..).unwrap_or(&[]);
                    for (slot, delta) in chunk.iter_mut().zip(values) {
                        *slot += *delta;
                    }
                }
            });
    }
}

/// One sample's loss and gradient, with the checks that read only that sample
/// already made.
struct SampleOutcome {
    loss: f32,
    gradient: ShdArmGradient,
    /// `loss` and every gradient entry are finite.
    finite: bool,
    /// What per-sample clipping did; `None` when it is off or the sample is not
    /// finite (clipping is never attempted on a non-finite gradient).
    clip: Option<ClipOutcome>,
}

/// Compute independent sample gradients in parallel while preserving the
/// caller's index order for the subsequent floating-point reduction.
///
/// The finite scan, the clip norm and the clip scale each read and write only
/// the one sample's gradient, so they run here, on the worker that produced it,
/// rather than serially after the barrier. The caller applies their verdicts in
/// batch order.
fn ordered_sample_gradients(
    weights: &ShdArmWeights,
    weight_layout: &ShdArmWeightLayout,
    train: &[MatchedShdSample],
    indices: &[usize],
    surrogate_scale: f32,
    tau_m: f32,
    clip_sample_grad_norm: Option<f64>,
) -> Vec<Result<SampleOutcome, String>> {
    indices
        .par_iter()
        .map_init(ShdArmWorkspace::default, |workspace, &index| {
            let (loss, mut gradient) = shd_matched_loss_only_and_gradient_arm_tau_with_workspace(
                weights,
                weight_layout,
                &train[index],
                surrogate_scale,
                tau_m,
                workspace,
            )?;
            let finite = loss.is_finite() && gradient.all_finite();
            let clip = match clip_sample_grad_norm {
                Some(threshold) if finite => Some(clip_by_global_norm(&mut gradient, threshold)),
                _ => None,
            };
            Ok(SampleOutcome {
                loss,
                gradient,
                finite,
                clip,
            })
        })
        .collect()
}

struct Evaluation {
    accuracy: f64,
    classes_predicted: usize,
    majority_prediction: f64,
    mean_firing_rate: f64,
    silent_fraction: f64,
    saturated_fraction: f64,
    /// Test samples whose forward produced a non-finite logit.
    ///
    /// # The hole this closes
    ///
    /// `AUDIT_2026-08-03_RUST_DEFECT_REGISTER.md` §3 records it verbatim and it
    /// went unfixed until 2026-08-29: *"a cell whose logits are non-finite
    /// still reports a `prediction` and an `accuracy` as if meaningful.
    /// `non_finite_events` counts gradient/update excursions, not forward
    /// ones."*
    ///
    /// `argmax` orders by `total_cmp`, under which NaN sorts **above** every
    /// real, so a NaN logit does not crash and does not abstain — it wins, and
    /// its class is counted as a prediction. The fully-degenerate case was
    /// already caught downstream, because every sample then predicts one class
    /// and the pass predicate requires `classes_predicted == n_classes`. **The
    /// partial case was not caught by anything**: a minority of poisoned
    /// samples leaves the class histogram healthy and silently moves
    /// `accuracy`, which is the campaign's primary quantity, beside
    /// `non_finite_events: 0`.
    ///
    /// This is the register's dominant failure class — a guard that cannot fire
    /// — in the one field every published number is built from.
    non_finite_forward: usize,
}

fn evaluate(
    weights: &ShdArmWeights,
    samples: &[MatchedShdSample],
    tau_m: f32,
) -> Result<Evaluation, String> {
    let mut correct = 0usize;
    let mut predictions = vec![0usize; weights.base.n_classes];
    let mut unit_rate = vec![0.0_f64; weights.base.hidden];
    let weight_layout = ShdArmWeightLayout::prepare(weights);
    // Same discipline as the training loop: evaluate in parallel, accumulate in
    // sample order. `correct` and `predictions` are integer counts and could not
    // care, but `unit_rate` is a float sum and would drift with thread count if
    // the order were not pinned. It feeds `mean_firing_rate`, `silent_fraction`
    // and `saturated_fraction` — three Gate F compared fields.
    let mut non_finite_forward = 0usize;
    for chunk in samples.chunks(PARALLEL_CHUNK) {
        // Finiteness is decided inside the closure, on the logits themselves,
        // and returned as a flag rather than by carrying `logits` out — the
        // vector is `n_classes` long per sample and cloning it would cost the
        // evaluation pass for a boolean. The count is an integer, so unlike
        // `unit_rate` it does not depend on accumulation order.
        let computed: Vec<SampleEval> = chunk
            .par_iter()
            .map(|sample| {
                shd_matched_forward_arm_tau(weights, &weight_layout, sample, tau_m).map(
                    |(forward, _)| {
                        let finite = forward.logits.iter().all(|value| value.is_finite());
                        (forward.prediction, forward.rates, finite)
                    },
                )
            })
            .collect();
        for (sample, outcome) in chunk.iter().zip(computed) {
            let (prediction, rates, logits_finite) = outcome?;
            if !logits_finite {
                non_finite_forward += 1;
            }
            correct += usize::from(prediction == sample.label as usize);
            predictions[prediction] += 1;
            for (unit, rate) in unit_rate.iter_mut().zip(rates) {
                *unit += f64::from(rate);
            }
        }
    }
    for rate in &mut unit_rate {
        *rate /= samples.len() as f64;
    }
    let classes_predicted = predictions.iter().filter(|&&count| count > 0).count();
    let majority_prediction =
        predictions.iter().copied().max().unwrap_or(0) as f64 / samples.len() as f64;
    let mean_firing_rate = unit_rate.iter().sum::<f64>() / weights.base.hidden.max(1) as f64;
    let silent_fraction =
        unit_rate.iter().filter(|&&rate| rate <= 1e-6).count() as f64 / weights.base.hidden as f64;
    let saturated_fraction =
        unit_rate.iter().filter(|&&rate| rate >= 0.95).count() as f64 / weights.base.hidden as f64;
    Ok(Evaluation {
        accuracy: correct as f64 / samples.len() as f64,
        classes_predicted,
        majority_prediction,
        mean_firing_rate,
        silent_fraction,
        saturated_fraction,
        non_finite_forward,
    })
}

fn to_matched(sample: &FramedShdSample) -> MatchedShdSample {
    MatchedShdSample::new(
        sample.label,
        sample
            .frames
            .iter()
            .map(|frame| frame.values.clone())
            .collect(),
        sample.n_inputs,
        sample.dt_ms,
    )
}

/// `--attn-readout default|no-position|qk-norm|no-position+qk-norm`.
///
/// Absent means `default`, which writes a `SHDWGT3` file byte-identical to what
/// this subcommand produced before the flag existed.
///
/// Spelled as one flag with named values rather than two booleans so that a
/// plan entry naming the read-out cannot be half-applied: `--attn-qk-norm` with
/// a typo in a second flag would have produced a cell that ran one variant and
/// was scored as another.
fn readout_label(variant: ReadoutVariant) -> &'static str {
    match (
        variant.no_position,
        variant.qk_norm,
        variant.centered_position,
    ) {
        (false, false, false) => "default",
        (true, false, false) => "no-position",
        (false, true, false) => "qk-norm",
        (true, true, false) => "no-position+qk-norm",
        (false, false, true) => "centered-position",
        (false, true, true) => "centered-position+qk-norm",
        (true, _, true) => "invalid",
    }
}

fn optional_readout(args: &[String]) -> Result<ReadoutVariant, String> {
    let Some(index) = args.iter().position(|value| value == "--attn-readout") else {
        return Ok(ReadoutVariant::DEFAULT);
    };
    let value = args
        .get(index + 1)
        .ok_or_else(|| "--attn-readout requires a value".to_string())?;
    match value.as_str() {
        "default" => Ok(ReadoutVariant::DEFAULT),
        "no-position" => Ok(ReadoutVariant {
            no_position: true,
            qk_norm: false,
            centered_position: false,
        }),
        "qk-norm" => Ok(ReadoutVariant {
            no_position: false,
            qk_norm: true,
            centered_position: false,
        }),
        "no-position+qk-norm" => Ok(ReadoutVariant {
            no_position: true,
            qk_norm: true,
            centered_position: false,
        }),
        "centered-position" => Ok(ReadoutVariant {
            no_position: false,
            qk_norm: false,
            centered_position: true,
        }),
        "centered-position+qk-norm" => Ok(ReadoutVariant {
            no_position: false,
            qk_norm: true,
            centered_position: true,
        }),
        other => Err(format!(
            "unknown --attn-readout {other:?}; expected default, no-position, \
             qk-norm, no-position+qk-norm, centered-position or centered-position+qk-norm"
        )),
    }
}

/// `--temporal <label>`. Absent means intact.
///
/// The vocabulary lives in [`TemporalCondition::parse`] and nowhere else, so a
/// new operator cannot be reachable from the command line without also being
/// reachable from the invariant table that gates it.
fn optional_temporal(args: &[String]) -> Result<Option<TemporalCondition>, String> {
    match args.iter().position(|value| value == "--temporal") {
        Some(index) => {
            let value = args
                .get(index + 1)
                .ok_or_else(|| "--temporal requires a value".to_string())?;
            Ok(Some(TemporalCondition::parse(value)?))
        }
        None => Ok(None),
    }
}

fn optional_u64(args: &[String], flag: &str) -> Result<Option<u64>, String> {
    match args.iter().position(|value| value == flag) {
        Some(index) => {
            let value = args
                .get(index + 1)
                .ok_or_else(|| format!("{flag} requires a value"))?;
            Ok(Some(parse_u64(value, flag)?))
        }
        None => Ok(None),
    }
}

/// `--arm ff+fixed|ff+alif|rec+fixed|rec+alif`. Absent means ff+fixed, so every
/// existing invocation keeps its current behaviour.
fn optional_arm(args: &[String]) -> Result<Option<MatchedArm>, String> {
    match args.iter().position(|value| value == "--arm") {
        Some(index) => {
            let value = args
                .get(index + 1)
                .ok_or_else(|| "--arm requires a value".to_string())?;
            Ok(Some(MatchedArm::parse(value)?))
        }
        None => Ok(None),
    }
}

fn parse_contract(value: &str) -> Result<ShdEventContract, String> {
    if let Some(frame_ms) = value.strip_circumfix("published-", "ms") {
        return ShdEventContract::published(parse_u32(frame_ms, "published frame_ms")?);
    }
    if let Some(frames) = value.strip_prefix("fixed-t") {
        return ShdEventContract::fixed(parse_usize(frames, "fixed frames")?);
    }
    Err(format!("unknown contract: {value}"))
}

fn parse_geometry(value: &str) -> Result<FrequencyGeometry, String> {
    match value {
        "channels-700" | "700" => Ok(FrequencyGeometry::Channels700),
        "adjacent-sum-5" | "140" => Ok(FrequencyGeometry::AdjacentSum5),
        _ => Err(format!("unknown geometry: {value}")),
    }
}

fn required(args: &[String], flag: &str) -> Result<String, String> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|index| args.get(index + 1))
        .cloned()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn required_path(args: &[String], flag: &str) -> Result<PathBuf, String> {
    Ok(PathBuf::from(required(args, flag)?))
}

fn optional_path(args: &[String], flag: &str) -> Result<Option<PathBuf>, String> {
    match args.iter().position(|arg| arg == flag) {
        Some(index) => Ok(Some(PathBuf::from(
            args.get(index + 1)
                .ok_or_else(|| format!("{flag} requires a value"))?,
        ))),
        None => Ok(None),
    }
}

fn optional_usize(args: &[String], flag: &str) -> Result<Option<usize>, String> {
    match args.iter().position(|arg| arg == flag) {
        Some(index) => Ok(Some(parse_usize(
            args.get(index + 1)
                .ok_or_else(|| format!("{flag} requires a value"))?,
            flag,
        )?)),
        None => Ok(None),
    }
}

fn optional_f32(args: &[String], flag: &str) -> Result<Option<f32>, String> {
    match args.iter().position(|arg| arg == flag) {
        Some(index) => {
            let raw = args
                .get(index + 1)
                .ok_or_else(|| format!("{flag} requires a value"))?;
            Ok(Some(
                raw.parse().map_err(|error| format!("{flag}: {error}"))?,
            ))
        }
        None => Ok(None),
    }
}

/// Reject a structural size of zero.
///
/// `init` accepted `--hidden 0`, `--classes 0`, `--n-inputs 0` and `--n-train 0`
/// without complaint, and `train-cell` accepted `--epochs 0`. None of them is a
/// smaller experiment; each is a different kind of nothing. `--epochs 0` was the
/// worst: the training loop simply did not execute, and the cell was written
/// with `mechanical_status: COMPLETE`, an empty `epoch_mean_loss`, a
/// `mean_gradient_norm` of exactly 0.0, and a plausible chance-level accuracy of
/// 0.0839 — an untrained model recorded as a finished result, with nothing in
/// the artifact to say so.
fn require_positive(value: usize, name: &str) -> Result<usize, String> {
    if value == 0 {
        return Err(format!(
            "{name} must be at least 1; {name}=0 does not run a smaller \
             experiment, it produces a cell that measured nothing"
        ));
    }
    Ok(value)
}

fn parse_usize(value: &str, name: &str) -> Result<usize, String> {
    value.parse().map_err(|error| format!("{name}: {error}"))
}

fn parse_u32(value: &str, name: &str) -> Result<u32, String> {
    value.parse().map_err(|error| format!("{name}: {error}"))
}

fn parse_u64(value: &str, name: &str) -> Result<u64, String> {
    value.parse().map_err(|error| format!("{name}: {error}"))
}

/// FNV-1a over every parameter, matching `FramedShdSample::fingerprint`.
///
/// This replaces a hardcoded `"trained": false` in the temporal-sensitivity
/// payload. That field was a literal, not a measurement — the probe loads a
/// weight file and has no way to know whether it came from `init` or from a
/// completed `train-cell`. It was therefore **false on every trained run**,
/// including the one §4b of
/// `MEASUREMENT_2026-08-03_TEMPORAL_SENSITIVITY_POSITIVE_CONTROL.md` is built
/// on, where the untrained/trained distinction is the entire point. Only the
/// file path distinguished them.
///
/// A fingerprint is something the instrument can actually establish: two runs
/// carrying the same value used the same weights, and a trained cell's
/// `--save-final-weights` output fingerprints differently from the
/// initialisation it started at.
fn weight_fingerprint(weights: &ShdArmWeights) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut mix = |value: f32| {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    };
    for value in weights
        .base
        .w_in
        .iter()
        .chain(weights.base.w_out.iter())
        .chain(weights.base.b_out.iter())
        .chain(weights.w_rec.iter())
    {
        mix(*value);
    }
    hash
}

fn json_f64(values: &[f64]) -> String {
    let mut out = String::from("[");
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        // `{:.9}` renders a non-finite f64 as the bare token `inf`, which is not
        // valid JSON — so a diverging cell wrote a file no consumer could parse,
        // losing the very record that would explain the divergence. `json_f32`
        // already guarded this; `json_f64` did not. `null` matches that
        // convention and is what JSON has for "no value".
        if value.is_finite() {
            out.push_str(&format!("{value:.9}"));
        } else {
            out.push_str("null");
        }
    }
    out.push(']');
    out
}

/// Scalar counterpart of [`json_f64`]'s finiteness guard.
///
/// The cell payload interpolates several `f64` summaries with `{:.9}` directly.
/// `mean_gradient_norm` is the one observed to overflow, but any of them would
/// corrupt the file the same way.
fn json_scalar(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.9}")
    } else {
        "null".into()
    }
}

fn json_f32(values: &[f32]) -> String {
    let body = values
        .iter()
        .map(|value| {
            if value.is_finite() {
                format!("{value:.9}")
            } else {
                "null".into()
            }
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("[{body}]")
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    fs::write(&temporary, bytes).map_err(|error| error.to_string())?;
    fs::rename(&temporary, path).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {

    /// Every flag a real campaign invocation uses must be accepted.
    ///
    /// When `reject_unknown_flags` was added it omitted `--arm`, which is parsed
    /// in a shared helper and so never appeared in a per-function grep of the
    /// flag literals. That would have refused **every attention cell** in the
    /// next campaign. Gate F did not catch it, because no recorded regression
    /// cell uses an attention arm — so this list is the only thing standing
    /// between a flag-parsing change and a dead campaign.
    #[test]
    fn every_real_campaign_invocation_is_accepted() {
        let owned = |v: &[&str]| -> Vec<String> { v.iter().map(|s| (*s).to_string()).collect() };

        // The exact shapes `scripts/aws/run_cell.py` emits.
        let init_attention = owned(&[
            "--n-inputs",
            "140",
            "--hidden",
            "128",
            "--classes",
            "20",
            "--seed",
            "5170001",
            "--epochs",
            "400",
            "--n-train",
            "8156",
            "--weights",
            "w.bin",
            "--orders",
            "o.bin",
            "--arm",
            "ff+fixed+attn",
            "--attn-dim",
            "32",
            "--attn-layers",
            "4",
        ]);
        let init_recurrent = owned(&[
            "--n-inputs",
            "700",
            "--hidden",
            "256",
            "--classes",
            "20",
            "--seed",
            "5170001",
            "--epochs",
            "100",
            "--n-train",
            "8156",
            "--weights",
            "w.bin",
            "--orders",
            "o.bin",
            "--arm",
            "rec+alif",
            "--w-rec-scale",
            "1.0",
        ]);
        for (label, args) in [
            ("init+attn", &init_attention),
            ("init+rec", &init_recurrent),
        ] {
            assert!(
                reject_unknown_flags(args, INIT_FLAGS).is_ok(),
                "{label} was refused: {:?}",
                reject_unknown_flags(args, INIT_FLAGS)
            );
        }

        let train_full = owned(&[
            "--train-events",
            "t.events",
            "--test-events",
            "e.events",
            "--contract",
            "published-2ms",
            "--geometry",
            "adjacent-sum-5",
            "--weights",
            "w.bin",
            "--orders",
            "o.bin",
            "--epochs",
            "400",
            "--out",
            "cell.json",
            "--arm",
            "ff+fixed+attn",
            "--temporal",
            "bin-shuffled",
            "--temporal-seed",
            "5170001",
            "--surrogate-scale",
            "0.4",
            "--clip-grad-norm",
            "1.0",
            "--max-train",
            "8156",
            "--max-test",
            "2264",
            "--seed",
            "5170001",
        ]);
        assert!(
            reject_unknown_flags(&train_full, TRAIN_CELL_FLAGS).is_ok(),
            "the full train-cell shape was refused: {:?}",
            reject_unknown_flags(&train_full, TRAIN_CELL_FLAGS)
        );
    }

    /// The guard must still refuse what it exists to refuse.
    #[test]
    fn a_misspelled_flag_is_refused_rather_than_ignored() {
        let args: Vec<String> = ["--attn-dims", "32"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let refused = reject_unknown_flags(&args, INIT_FLAGS);
        assert!(refused.is_err(), "a typo must not be silently ignored");
        let message = refused.unwrap_err();
        assert!(
            message.contains("--attn-dims"),
            "the message must name the flag"
        );
        assert!(message.contains("--attn-dim"), "and list what was expected");
    }
    use super::*;
    use rayon::ThreadPoolBuilder;

    fn sample(sample_index: usize) -> MatchedShdSample {
        let frames = (0..12)
            .map(|time| {
                (0..5)
                    .map(|event| (((sample_index * 13 + time * 7 + event * 11) % 40), 1.0))
                    .collect()
            })
            .collect();
        MatchedShdSample::new(frames_label(sample_index), frames, 40, 2.0)
    }

    fn frames_label(sample_index: usize) -> u32 {
        (sample_index % 4) as u32
    }

    fn result_bits(results: Vec<Result<SampleOutcome, String>>) -> Vec<Vec<u32>> {
        results
            .into_iter()
            .map(|result| {
                let SampleOutcome { loss, gradient, .. } = result.expect("sample gradient");
                let mut bits = vec![loss.to_bits()];
                bits.extend(
                    gradient
                        .base
                        .w_in
                        .iter()
                        .chain(&gradient.base.w_out)
                        .chain(&gradient.base.b_out)
                        .chain(&gradient.w_rec)
                        .map(|value| value.to_bits()),
                );
                if let Some(attention) = &gradient.attn {
                    bits.extend(attention.iter_all().map(|value| value.to_bits()));
                }
                bits
            })
            .collect()
    }

    /// A forward that overflows must not be scored as if it had not.
    ///
    /// `AUDIT_2026-08-03_RUST_DEFECT_REGISTER.md` §3 named this and it stayed
    /// open until 2026-08-29. The fixture is deliberately the REALISTIC shape —
    /// every weight finite, the logits overflowing during accumulation — rather
    /// than a NaN poked into a weight vector, because that is what h1024
    /// actually does at peak gradient norms of 4.9e32, and because a
    /// non-finite *weight* is already rejected at construction.
    ///
    /// Two assertions, and the second is the one that matters. `argmax` orders
    /// by `total_cmp`, under which NaN outranks every real: an overflowing
    /// forward does not crash and does not abstain, it wins and is counted. So
    /// the pre-fix code returned a well-formed accuracy here, and the only way
    /// to see the difference is to look at the new counter.
    #[test]
    fn a_forward_that_overflows_is_counted_rather_than_scored() {
        let samples: Vec<_> = (0..8).map(sample).collect();

        let healthy = ShdArmWeights::new(
            ShdMatchedWeights::deterministic(40, 8, 4, 7),
            MatchedArm::ALL[0],
            Vec::new(),
        )
        .expect("arm");
        let clean =
            evaluate(&healthy, &samples, binn_learn::MATCHED_PHYSICAL_TAU_MS).expect("evaluate");
        assert_eq!(
            clean.non_finite_forward, 0,
            "the healthy fixture already overflows; it cannot show the defect"
        );

        // Every other field, pinned to the value the PRE-FIX code produced.
        //
        // These six numbers were captured by running this fixture through
        // `evaluate` at the commit before the guard existed, not by reading
        // them back off the new implementation. That is the whole point: the
        // guard reads `forward.logits`, which the forward already computed and
        // returned, and adds an integer count — so a healthy cell's
        // measurements must be untouched. Gate F would normally establish that
        // over archived cells, and it cannot run in a worktree without the
        // initialization artefacts, so the property is pinned here instead of
        // being argued from the diff.
        assert_eq!(clean.accuracy, 0.125);
        assert_eq!(clean.classes_predicted, 3);
        assert_eq!(clean.majority_prediction, 0.5);
        assert_eq!(clean.mean_firing_rate, 0.04817708465270698);
        assert_eq!(clean.silent_fraction, 0.375);
        assert_eq!(clean.saturated_fraction, 0.0);

        // Finite weights near the top of f32's range, in the READ-OUT only.
        //
        // Inflating `w_in` instead does not work, and the reason is worth
        // keeping: the membrane goes to `inf` on the first frame, the next step
        // computes `alpha * inf * (1.0 - 1.0)` and gets NaN, and `NaN >=
        // threshold` is false — so the neuron simply stops spiking and the
        // read-out stays finite. The spiking nonlinearity absorbs an input-side
        // overflow. It cannot absorb an output-side one: rates are healthy, in
        // [0, 1], and `b_out + sum(w_out * rate)` leaves f32's range.
        // `w_in` is raised only enough to make every unit fire every frame, so
        // the rates are ~1.0 and the read-out sum is eight terms of 3e38 rather
        // than eight terms of 3e38 times a small duty cycle. At the
        // deterministic init the rates are low enough that the sum stays inside
        // f32 and the fixture silently stops demonstrating anything — which it
        // did on the first attempt, so the firing rate is asserted below.
        let mut base = ShdMatchedWeights::deterministic(40, 8, 4, 7);
        base.w_in.fill(1.0);
        base.w_out.fill(3.0e38);
        assert!(
            base.w_in
                .iter()
                .chain(base.w_out.iter())
                .all(|v| v.is_finite()),
            "the fixture must overflow in the FORWARD, not in the weights"
        );
        let overflowing = ShdArmWeights::new(base, MatchedArm::ALL[0], Vec::new()).expect("arm");

        let poisoned = evaluate(&overflowing, &samples, binn_learn::MATCHED_PHYSICAL_TAU_MS)
            .expect("evaluate");
        // The fixture's own precondition: if the units stop firing, the
        // read-out sum shrinks back inside f32 and the assertion below would
        // pass or fail for a reason that has nothing to do with the guard.
        assert!(
            poisoned.mean_firing_rate > 0.5,
            "fixture fires at {:.4}; the read-out sum will not leave f32's range",
            poisoned.mean_firing_rate
        );
        assert_eq!(
            poisoned.non_finite_forward,
            samples.len(),
            "every sample's logits are non-finite and every one must be counted"
        );
        // The defect, stated as an assertion: the accuracy is still a
        // well-formed number in [0, 1]. Nothing about the value itself reveals
        // that it was computed over poisoned forwards, which is exactly why the
        // count has to exist and has to reach the pass predicate.
        assert!(
            (0.0..=1.0).contains(&poisoned.accuracy),
            "accuracy {} is not in [0, 1]",
            poisoned.accuracy
        );
    }

    /// Thread-count independence, for **every arm** and at prime thread counts.
    ///
    /// This previously ran one arm — `ff+fixed+attn` — at 1 thread against 4.
    /// Every cell in the record is produced by this reduction, and a
    /// thread-count dependence would change results silently rather than
    /// loudly: `par_iter().collect()` on an indexed parallel iterator preserves
    /// order, so `add_assign` must see identical addends in an identical
    /// sequence, and float addition is not associative enough to forgive
    /// anything less.
    ///
    /// Prime counts are included deliberately. A chunking bug that divides
    /// evenly into the batch is invisible at 1, 2, 4 and 8 and appears at 3, 5
    /// or 7 — and `PARALLEL_CHUNK` is 64, so an off-by-one in the sub-chunk
    /// walk would land exactly there.
    #[test]
    fn parallelism_is_bit_identical_to_serial_for_every_arm() {
        const THREADS: [usize; 6] = [1, 2, 3, 5, 8, 16];
        let train: Vec<_> = (0..16).map(sample).collect();
        let indices: Vec<_> = (0..train.len()).collect();

        for arm in MatchedArm::ALL.into_iter().chain(MatchedArm::ALL_ATTENTION) {
            let base = ShdMatchedWeights::deterministic(40, 8, 4, 7);
            let w_rec = if arm.recurrent {
                (0..8 * 8)
                    .map(|i| (((i % 13) as f32) - 6.0) * 1.3e-2)
                    .collect()
            } else {
                Vec::new()
            };
            let weights = if arm.attention {
                let config = AttentionConfig::new(32, 4).expect("attention config");
                let attention =
                    AttentionParams::deterministic(8, 4, config, 11).expect("attention parameters");
                ShdArmWeights::new_attentive(base, arm, w_rec, attention).expect("attention arm")
            } else {
                ShdArmWeights::new(base, arm, w_rec).expect("arm")
            };

            let run = |threads| {
                let weight_layout = ShdArmWeightLayout::prepare(&weights);
                ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("thread pool")
                    .install(|| {
                        result_bits(ordered_sample_gradients(
                            &weights,
                            &weight_layout,
                            &train,
                            &indices,
                            1.0,
                            binn_learn::MATCHED_PHYSICAL_TAU_MS,
                            None,
                        ))
                    })
            };

            let serial = run(1);
            // A gradient of all zeros would be thread-count independent for
            // reasons that have nothing to do with the reduction.
            assert!(
                serial.iter().any(|bits| bits
                    .iter()
                    .any(|value| *value != 0 && *value != 0x8000_0000)),
                "{}: fixture produced an all-zero gradient; the comparison is vacuous",
                arm.label()
            );
            for threads in THREADS {
                assert_eq!(
                    serial,
                    run(threads),
                    "{} differs between 1 and {threads} threads",
                    arm.label()
                );
            }
        }
    }

    /// The training chunk length is a memory and scheduling knob only: the
    /// batch reduction folds gradients in batch order for every value of it.
    /// 64 and the whole batch are the two values the adaptive rule picks
    /// between; 70 samples makes them differ (64 + 6 against 70), and 1 and 7
    /// put the boundary everywhere else. Per-sample clipping is on so the
    /// branch that rewrites each addend is covered too.
    #[test]
    fn training_reduction_is_bit_identical_for_every_chunk_length() {
        let train: Vec<_> = (0..70).map(sample).collect();
        let batch: Vec<_> = (0..train.len()).collect();

        for arm in MatchedArm::ALL.into_iter().chain(MatchedArm::ALL_ATTENTION) {
            let base = ShdMatchedWeights::deterministic(40, 8, 4, 7);
            let w_rec = if arm.recurrent {
                (0..8 * 8)
                    .map(|i| (((i % 13) as f32) - 6.0) * 1.3e-2)
                    .collect()
            } else {
                Vec::new()
            };
            let weights = if arm.attention {
                let config = AttentionConfig::new(32, 4).expect("attention config");
                let attention =
                    AttentionParams::deterministic(8, 4, config, 11).expect("attention parameters");
                ShdArmWeights::new_attentive(base, arm, w_rec, attention).expect("attention arm")
            } else {
                ShdArmWeights::new(base, arm, w_rec).expect("arm")
            };
            let weight_layout = ShdArmWeightLayout::prepare(&weights);

            let reduce = |chunk_len: usize| {
                let mut diagnostics = TrainDiagnostics::default();
                let mut gradient = ShdArmGradient::zeros_like(&weights);
                accumulate_batch_gradient(
                    &weights,
                    &weight_layout,
                    &train,
                    &batch,
                    chunk_len,
                    1.0,
                    binn_learn::MATCHED_PHYSICAL_TAU_MS,
                    Some(1.0e-3),
                    0,
                    &mut diagnostics,
                    &mut gradient,
                )
                .expect("batch gradient");
                let mut bits = vec![diagnostics.loss_sum.to_bits() as u32];
                bits.push((diagnostics.loss_sum.to_bits() >> 32) as u32);
                bits.extend(
                    gradient
                        .base
                        .w_in
                        .iter()
                        .chain(&gradient.base.w_out)
                        .chain(&gradient.base.b_out)
                        .chain(&gradient.w_rec)
                        .map(|value| value.to_bits()),
                );
                if let Some(attention) = &gradient.attn {
                    bits.extend(attention.iter_all().map(|value| value.to_bits()));
                }
                (bits, diagnostics.samples, diagnostics.clipped_samples)
            };

            let reference = reduce(PARALLEL_CHUNK);
            assert!(
                reference.0[2..]
                    .iter()
                    .any(|bits| *bits != 0 && *bits != 0x8000_0000),
                "{}: fixture produced an all-zero gradient; the comparison is vacuous",
                arm.label()
            );
            assert_eq!(reference.1, batch.len());
            for chunk_len in [1, 7, batch.len(), 4096] {
                assert_eq!(
                    reference,
                    reduce(chunk_len),
                    "{}: chunk length {chunk_len} differs from {PARALLEL_CHUNK}",
                    arm.label()
                );
            }
        }
    }

    fn arm_weights(arm: MatchedArm) -> ShdArmWeights {
        let base = ShdMatchedWeights::deterministic(40, 8, 4, 7);
        let w_rec = if arm.recurrent {
            (0..8 * 8)
                .map(|i| (((i % 13) as f32) - 6.0) * 1.3e-2)
                .collect()
        } else {
            Vec::new()
        };
        if arm.attention {
            let config = AttentionConfig::new(32, 4).expect("attention config");
            let attention =
                AttentionParams::deterministic(8, 4, config, 11).expect("attention parameters");
            ShdArmWeights::new_attentive(base, arm, w_rec, attention).expect("attention arm")
        } else {
            ShdArmWeights::new(base, arm, w_rec).expect("arm")
        }
    }

    fn gradient_bits(gradient: &ShdArmGradient) -> Vec<u32> {
        gradient_slices(gradient)
            .into_iter()
            .flatten()
            .map(|value| value.to_bits())
            .collect()
    }

    /// The reduction exactly as it stood before it was parallelised: one sample
    /// at a time, finite check, clip, `add_assign`, in batch order.
    fn serial_reduction(
        weights: &ShdArmWeights,
        layout: &ShdArmWeightLayout,
        train: &[MatchedShdSample],
        batch: &[usize],
        clip: Option<f64>,
    ) -> (f64, usize, usize, ShdArmGradient) {
        let mut gradient = ShdArmGradient::zeros_like(weights);
        let (mut loss_sum, mut samples, mut clipped) = (0.0_f64, 0, 0);
        let mut workspace = ShdArmWorkspace::default();
        for &index in batch {
            let (loss, mut sample_gradient) =
                shd_matched_loss_only_and_gradient_arm_tau_with_workspace(
                    weights,
                    layout,
                    &train[index],
                    1.0,
                    binn_learn::MATCHED_PHYSICAL_TAU_MS,
                    &mut workspace,
                )
                .expect("sample gradient");
            loss_sum += f64::from(loss);
            samples += 1;
            assert!(loss.is_finite() && sample_gradient.all_finite());
            if let Some(threshold) = clip {
                if clip_by_global_norm(&mut sample_gradient, threshold) == ClipOutcome::Bound {
                    clipped += 1;
                }
            }
            gradient.add_assign(&sample_gradient);
        }
        (loss_sum, samples, clipped, gradient)
    }

    /// The parallel reduction against the serial one-sample-at-a-time loop it
    /// replaced (not merely against itself at another chunk length), for every
    /// arm, with and without per-sample clipping, across thread counts and
    /// sub-chunk lengths.
    #[test]
    fn parallel_reduction_equals_the_serial_add_assign_loop_for_every_arm() {
        let train: Vec<_> = (0..24).map(sample).collect();
        let batch: Vec<_> = (0..train.len()).collect();
        let mut compared = Vec::new();
        for arm in MatchedArm::ALL.into_iter().chain(MatchedArm::ALL_ATTENTION) {
            let weights = arm_weights(arm);
            let layout = ShdArmWeightLayout::prepare(&weights);
            for clip in [None, Some(1.0e-3)] {
                let (loss_sum, samples, clipped, expected) =
                    serial_reduction(&weights, &layout, &train, &batch, clip);
                assert!(
                    gradient_bits(&expected)
                        .iter()
                        .any(|bits| *bits != 0 && *bits != 0x8000_0000),
                    "{}: all-zero gradient, comparison is vacuous",
                    arm.label()
                );
                if clip.is_some() {
                    assert!(clipped > 0, "{}: clipping never bound", arm.label());
                }
                for threads in [1, 2, 3, 8] {
                    for chunk_len in [1, 5, batch.len()] {
                        let mut diagnostics = TrainDiagnostics::default();
                        let mut gradient = ShdArmGradient::zeros_like(&weights);
                        ThreadPoolBuilder::new()
                            .num_threads(threads)
                            .build()
                            .expect("thread pool")
                            .install(|| {
                                accumulate_batch_gradient(
                                    &weights,
                                    &layout,
                                    &train,
                                    &batch,
                                    chunk_len,
                                    1.0,
                                    binn_learn::MATCHED_PHYSICAL_TAU_MS,
                                    clip,
                                    0,
                                    &mut diagnostics,
                                    &mut gradient,
                                )
                            })
                            .expect("batch gradient");
                        let label = format!(
                            "{} clip {clip:?} threads {threads} chunk {chunk_len}",
                            arm.label()
                        );
                        assert_eq!(
                            diagnostics.loss_sum.to_bits(),
                            loss_sum.to_bits(),
                            "{label}"
                        );
                        assert_eq!(diagnostics.samples, samples, "{label}");
                        assert_eq!(diagnostics.clipped_samples, clipped, "{label}");
                        assert_eq!(
                            gradient_bits(&gradient),
                            gradient_bits(&expected),
                            "{label}"
                        );
                        compared.push(label);
                    }
                }
            }
        }
        let arms = MatchedArm::ALL.len() + MatchedArm::ALL_ATTENTION.len();
        assert_eq!(compared.len(), arms * 2 * 4 * 3);
    }

    /// The range-parallel fold against `add_assign`, on values chosen to break
    /// a reordered or skipped addition: signed zeros, subnormals, infinities,
    /// NaN, and magnitudes that absorb each other. Range lengths put the
    /// boundaries on, before and after the vector lengths.
    #[test]
    fn range_parallel_fold_is_bit_identical_to_serial_add_assign() {
        let mut rng = PortableRng::new(0xF01D);
        for arm in [MatchedArm::FF_FIXED, MatchedArm::ALL_ATTENTION[0]] {
            let weights = arm_weights(arm);
            let awkward = |rng: &mut PortableRng| match rng.next_u64() % 12 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(1 + (rng.next_u64() % 0x7f_ffff) as u32),
                3 => 1.0e30,
                4 => -1.0e30,
                5 => f32::INFINITY,
                6 => f32::NAN,
                7 => 1.0e-30,
                _ => rng.uniform(-1.0, 1.0),
            };
            let samples: Vec<ShdArmGradient> = (0..9)
                .map(|_| {
                    let mut gradient = ShdArmGradient::zeros_like(&weights);
                    for slice in gradient_slices_mut(&mut gradient) {
                        for value in slice {
                            *value = awkward(&mut rng);
                        }
                    }
                    gradient
                })
                .collect();
            let mut start = ShdArmGradient::zeros_like(&weights);
            for slice in gradient_slices_mut(&mut start) {
                for value in slice {
                    *value = awkward(&mut rng);
                }
            }
            let mut expected = start.clone();
            for sample in &samples {
                expected.add_assign(sample);
            }
            for threads in [1, 2, 3, 7] {
                for range_len in [1, 2, 3, 7, 64, 2048, 1 << 20] {
                    let mut got = start.clone();
                    ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .expect("thread pool")
                        .install(|| fold_sample_gradients_in_ranges(&mut got, &samples, range_len));
                    assert_eq!(
                        gradient_bits(&got),
                        gradient_bits(&expected),
                        "{} threads {threads} range {range_len}",
                        arm.label()
                    );
                }
            }
        }
    }

    /// A non-finite sample ends the reduction with the same error and the same
    /// counters as before, and nothing from it reaches the gradient.
    #[test]
    fn a_non_finite_sample_stops_the_reduction_with_the_same_error() {
        let train: Vec<_> = (0..6).map(sample).collect();
        let batch: Vec<_> = (0..train.len()).collect();
        let mut weights = arm_weights(MatchedArm::FF_FIXED);
        weights.base.w_out[0] = f32::NAN;
        let layout = ShdArmWeightLayout::prepare(&weights);
        let mut diagnostics = TrainDiagnostics::default();
        let mut gradient = ShdArmGradient::zeros_like(&weights);
        let error = accumulate_batch_gradient(
            &weights,
            &layout,
            &train,
            &batch,
            4,
            1.0,
            binn_learn::MATCHED_PHYSICAL_TAU_MS,
            Some(1.0e-3),
            17,
            &mut diagnostics,
            &mut gradient,
        )
        .expect_err("a NaN weight must not train");
        assert_eq!(error, "non-finite training value at optimizer step 17");
        assert_eq!(diagnostics.samples, 1);
        assert_eq!(diagnostics.clipped_samples, 0);
        assert_eq!(
            gradient_bits(&gradient),
            gradient_bits(&ShdArmGradient::zeros_like(&weights))
        );
    }

    #[test]
    fn training_chunk_is_adaptive_between_the_floor_and_the_batch() {
        let base = ShdMatchedWeights::deterministic(40, 8, 4, 7);
        let weights = ShdArmWeights::new(base, MatchedArm::ALL[0], Vec::new()).expect("arm");
        let small = ShdArmGradient::zeros_like(&weights);
        assert_eq!(training_chunk_len(&small, 256), 256);
        assert_eq!(training_chunk_len(&small, 10), PARALLEL_CHUNK);
        let mut large = small.clone();
        large.base.w_in = vec![0.0; GRADIENT_BUDGET_BYTES / 4];
        assert_eq!(training_chunk_len(&large, 256), PARALLEL_CHUNK);
    }

    /// Write a minimal `SHDEVT1` event cache, matching
    /// `scripts/shd_calibration/data.py::write_event_cache`.
    fn write_event_cache(path: &Path, samples: usize) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"SHDEVT1\0");
        bytes.extend_from_slice(&(samples as u32).to_le_bytes());
        for index in 0..samples {
            bytes.extend_from_slice(&((index % 4) as u32).to_le_bytes());
            let events = 40usize;
            bytes.extend_from_slice(&(events as u32).to_le_bytes());
            for event in 0..events {
                // Ascending in time, which the cache writer guarantees by
                // sorting; the framing path relies on `first`/`last`.
                let time_s = 0.01 + (event as f32) * 0.004;
                let channel = ((index * 7 + event * 13) % 140) as u16;
                bytes.extend_from_slice(&time_s.to_bits().to_le_bytes());
                bytes.extend_from_slice(&channel.to_le_bytes());
                bytes.extend_from_slice(&0u16.to_le_bytes());
            }
        }
        fs::write(path, bytes).unwrap();
    }

    fn owned(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    /// Strip the two fields that differ on every run by construction.
    fn without_timings(cell: &str) -> String {
        cell.split(',')
            .filter(|field| {
                !field.starts_with("\"wall_secs\"")
                    && !field.starts_with("\"emitted_unix_s\"")
                    && !field.starts_with("\"emitted_utc\"")
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    /// A probed cell and an unprobed one are the same cell.
    ///
    /// # Why this is not left to the type system
    ///
    /// `probe_readout` takes `&ShdArmWeights`, so the compiler already forbids
    /// it from writing to the weights, and it draws no randomness because there
    /// is no stream for it to draw from. Both are real arguments and neither is
    /// what this campaign has learned to trust.
    ///
    /// What the compiler does *not* forbid is the probe changing the run
    /// through a shared resource: it calls into rayon from inside the epoch
    /// loop, and the training loop's bit-identity rests on `par_iter().collect()`
    /// preserving index order. If probing perturbed that — a nested pool, a
    /// changed thread count, a work-stealing interaction — every cell in a
    /// probed wave would differ from its unprobed twin in the last bits, and
    /// nothing else in the harness would say so.
    ///
    /// So the assertion is the strong one: every measured field, byte for byte.
    #[test]
    fn probing_does_not_change_the_cell() {
        let directory = std::env::temp_dir().join("shd-instrument-probe-identity");
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        let train = directory.join("train.bin");
        let test = directory.join("test.bin");
        write_event_cache(&train, 24);
        write_event_cache(&test, 12);
        let weights = directory.join("w.bin");
        let orders = directory.join("o.bin");

        init(&owned(&[
            "--n-inputs",
            "140",
            "--hidden",
            "8",
            "--classes",
            "4",
            "--seed",
            "5170001",
            "--epochs",
            "3",
            "--n-train",
            "24",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--arm",
            "ff+fixed+attn",
            "--attn-dim",
            "4",
            "--attn-layers",
            "2",
        ]))
        .unwrap();

        let run = |out: &Path, probe: Option<&Path>| {
            let mut args = owned(&[
                "--train-events",
                train.to_str().unwrap(),
                "--test-events",
                test.to_str().unwrap(),
                "--contract",
                "published-2ms",
                "--geometry",
                "adjacent-sum-5",
                "--epochs",
                "3",
                "--weights",
                weights.to_str().unwrap(),
                "--orders",
                orders.to_str().unwrap(),
                "--out",
                out.to_str().unwrap(),
                "--arm",
                "ff+fixed+attn",
            ]);
            if let Some(path) = probe {
                args.extend(owned(&[
                    "--probe-epochs",
                    "1,3",
                    "--probe-out",
                    path.to_str().unwrap(),
                ]));
                args.extend(owned(&["--probe-max-samples", "8"]));
            }
            train_cell(&args).unwrap();
            fs::read_to_string(out).unwrap()
        };

        let plain = run(&directory.join("plain.json"), None);
        let probe_file = directory.join("probe.jsonl");
        let probed = run(&directory.join("probed.json"), Some(&probe_file));
        assert_eq!(
            without_timings(&plain),
            without_timings(&probed),
            "probing moved the cell"
        );

        let probes = fs::read_to_string(&probe_file).unwrap();
        let lines: Vec<&str> = probes.lines().collect();
        assert_eq!(lines.len(), 2, "one line per probed epoch: {probes}");
        assert!(lines[0].contains("\"epoch\":1"), "{}", lines[0]);
        assert!(lines[1].contains("\"epoch\":3"), "{}", lines[1]);
        for line in &lines {
            assert!(line.contains("\"samples\":8"), "{line}");
            assert!(line.contains("\"normalised_entropy\":["), "{line}");
            assert!(!line.contains("NaN") && !line.contains("null"), "{line}");
        }
    }

    /// A probe request that could not be honoured is an error, not a silence.
    #[test]
    fn a_probe_that_cannot_run_refuses_rather_than_writing_nothing() {
        let directory = std::env::temp_dir().join("shd-instrument-probe-refusal");
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        let train = directory.join("train.bin");
        let test = directory.join("test.bin");
        write_event_cache(&train, 12);
        write_event_cache(&test, 8);
        let weights = directory.join("w.bin");
        let orders = directory.join("o.bin");
        init(&owned(&[
            "--n-inputs",
            "140",
            "--hidden",
            "8",
            "--classes",
            "4",
            "--seed",
            "5170001",
            "--epochs",
            "2",
            "--n-train",
            "12",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--arm",
            "ff+alif",
        ]))
        .unwrap();

        let base = owned(&[
            "--train-events",
            train.to_str().unwrap(),
            "--test-events",
            test.to_str().unwrap(),
            "--contract",
            "published-2ms",
            "--geometry",
            "adjacent-sum-5",
            "--epochs",
            "2",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--out",
            directory.join("cell.json").to_str().unwrap(),
            "--arm",
            "ff+alif",
        ]);

        // No attention block to diagnose.
        let mut with_probe = base.clone();
        with_probe.extend(owned(&[
            "--probe-epochs",
            "1",
            "--probe-out",
            directory.join("p.jsonl").to_str().unwrap(),
        ]));
        let error = train_cell(&with_probe).expect_err("ff+alif has no read-out to probe");
        assert!(error.contains("no attention block"), "{error}");

        // An epoch the run never reaches.
        let mut past_the_end = base.clone();
        past_the_end.extend(owned(&[
            "--probe-epochs",
            "1,9",
            "--probe-out",
            directory.join("p.jsonl").to_str().unwrap(),
        ]));
        let error = train_cell(&past_the_end).expect_err("epoch 9 of a 2-epoch cell");
        assert!(error.contains("outside the 1..=2"), "{error}");

        // Half a request.
        let mut half = base.clone();
        half.extend(owned(&["--probe-epochs", "1"]));
        assert!(
            train_cell(&half).is_err(),
            "--probe-epochs without --probe-out"
        );
        let mut other_half = base;
        other_half.extend(owned(&[
            "--probe-out",
            directory.join("p.jsonl").to_str().unwrap(),
        ]));
        assert!(
            train_cell(&other_half).is_err(),
            "--probe-out without --probe-epochs"
        );
    }

    fn write_speaker_sidecar(path: &Path, speakers: &[u16]) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"SHDSPK1\0");
        bytes.extend_from_slice(&(speakers.len() as u32).to_le_bytes());
        for &speaker in speakers {
            bytes.extend_from_slice(&speaker.to_le_bytes());
        }
        fs::write(path, bytes).unwrap();
    }

    /// A speaker-held-out split trains on the speakers it kept and reports the
    /// ones it did not, and every count adds up.
    #[test]
    fn the_speaker_split_holds_out_whole_speakers() {
        let directory = std::env::temp_dir().join("shd-instrument-speaker-split");
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        let train = directory.join("train.bin");
        let test = directory.join("test.bin");
        write_event_cache(&train, 30);
        write_event_cache(&test, 10);
        // Three speakers, unevenly represented, in the cache's own order.
        let speakers: Vec<u16> = (0..30).map(|index| (index % 3) as u16).collect();
        let sidecar = directory.join("train.speakers");
        write_speaker_sidecar(&sidecar, &speakers);

        let weights = directory.join("w.bin");
        let orders = directory.join("o.bin");
        // 20 of the 30 survive the split: speakers 0 and 1.
        init(&owned(&[
            "--n-inputs",
            "140",
            "--hidden",
            "8",
            "--classes",
            "4",
            "--seed",
            "5170001",
            "--epochs",
            "2",
            "--n-train",
            "20",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--arm",
            "ff+alif",
        ]))
        .unwrap();

        let out = directory.join("cell.json");
        train_cell(&owned(&[
            "--train-events",
            train.to_str().unwrap(),
            "--test-events",
            test.to_str().unwrap(),
            "--contract",
            "published-2ms",
            "--geometry",
            "adjacent-sum-5",
            "--epochs",
            "2",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--arm",
            "ff+alif",
            "--train-speakers",
            sidecar.to_str().unwrap(),
            "--val-speakers",
            "2",
        ]))
        .unwrap();
        let cell = fs::read_to_string(&out).unwrap();
        assert!(cell.contains("\"n_train\":20"), "{cell}");
        assert!(cell.contains("\"n_val\":10"), "{cell}");
        assert!(cell.contains("\"val_speakers\":\"2\""), "{cell}");
        assert!(cell.contains("\"val_accuracy\":"), "{cell}");
    }

    /// A cell that asked for no split emits exactly the cell it emitted before
    /// the flags existed.
    #[test]
    fn no_split_is_the_cell_that_was_there_before() {
        let directory = std::env::temp_dir().join("shd-instrument-no-split");
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        let train = directory.join("train.bin");
        let test = directory.join("test.bin");
        write_event_cache(&train, 20);
        write_event_cache(&test, 8);
        let weights = directory.join("w.bin");
        let orders = directory.join("o.bin");
        init(&owned(&[
            "--n-inputs",
            "140",
            "--hidden",
            "8",
            "--classes",
            "4",
            "--seed",
            "5170001",
            "--epochs",
            "2",
            "--n-train",
            "20",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--arm",
            "ff+alif",
        ]))
        .unwrap();
        let out = directory.join("cell.json");
        train_cell(&owned(&[
            "--train-events",
            train.to_str().unwrap(),
            "--test-events",
            test.to_str().unwrap(),
            "--contract",
            "published-2ms",
            "--geometry",
            "adjacent-sum-5",
            "--epochs",
            "2",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--arm",
            "ff+alif",
        ]))
        .unwrap();
        let cell = fs::read_to_string(&out).unwrap();
        for absent in ["n_val", "val_accuracy", "val_speakers"] {
            assert!(
                !cell.contains(absent),
                "{absent} leaked into an unsplit cell: {cell}"
            );
        }
    }

    /// Every way of asking for a split that cannot be honoured is an error.
    ///
    /// The positional correspondence between a cache and its sidecar is the
    /// whole design, and it is not self-checking: a sidecar of the wrong length
    /// would assign speakers to the wrong trials and the split would silently
    /// hold out an arbitrary subset. So the length check is against the cache's
    /// **declared** count and not against however many samples were loaded.
    #[test]
    fn a_split_that_cannot_be_honoured_refuses() {
        let directory = std::env::temp_dir().join("shd-instrument-split-refusal");
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        let train = directory.join("train.bin");
        let test = directory.join("test.bin");
        write_event_cache(&train, 20);
        write_event_cache(&test, 8);
        let speakers: Vec<u16> = (0..20).map(|index| (index % 2) as u16).collect();
        let sidecar = directory.join("train.speakers");
        write_speaker_sidecar(&sidecar, &speakers);
        let short = directory.join("short.speakers");
        write_speaker_sidecar(&short, &speakers[..12]);

        let weights = directory.join("w.bin");
        let orders = directory.join("o.bin");
        init(&owned(&[
            "--n-inputs",
            "140",
            "--hidden",
            "8",
            "--classes",
            "4",
            "--seed",
            "5170001",
            "--epochs",
            "2",
            "--n-train",
            "10",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--arm",
            "ff+alif",
        ]))
        .unwrap();
        let base = owned(&[
            "--train-events",
            train.to_str().unwrap(),
            "--test-events",
            test.to_str().unwrap(),
            "--contract",
            "published-2ms",
            "--geometry",
            "adjacent-sum-5",
            "--epochs",
            "2",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--out",
            directory.join("cell.json").to_str().unwrap(),
            "--arm",
            "ff+alif",
        ]);
        let with = |extra: &[&str]| {
            let mut args = base.clone();
            args.extend(owned(extra));
            train_cell(&args)
        };

        let error = with(&[
            "--train-speakers",
            short.to_str().unwrap(),
            "--val-speakers",
            "1",
        ])
        .expect_err("a 12-entry sidecar against a 20-sample cache");
        assert!(error.contains("positional"), "{error}");

        let error = with(&[
            "--train-speakers",
            sidecar.to_str().unwrap(),
            "--val-speakers",
            "9",
        ])
        .expect_err("speaker 9 has no trials");
        assert!(error.contains("no trials"), "{error}");

        let error = with(&[
            "--train-speakers",
            sidecar.to_str().unwrap(),
            "--val-speakers",
            "0,1",
        ])
        .expect_err("holding out every speaker");
        assert!(error.contains("nothing to train on"), "{error}");

        assert!(
            with(&["--train-speakers", sidecar.to_str().unwrap()]).is_err(),
            "--train-speakers without --val-speakers"
        );
        assert!(
            with(&["--val-speakers", "1"]).is_err(),
            "--val-speakers without --train-speakers"
        );
    }

    /// The probe writes parseable JSON on the arm it exists to explain.
    ///
    /// The h1024 collapse produces non-finite forwards — that is why
    /// `non_finite_forward` exists — and `{:.9}` renders a non-finite f64 as
    /// the bare token `inf`, which no JSON parser accepts. Unguarded, the probe
    /// would have written an unreadable file on precisely the cells it was
    /// built for, and the failure would have surfaced as "the analyser cannot
    /// read the probe output" hours after the compute was spent.
    #[test]
    fn a_probe_over_a_non_finite_read_out_is_still_json() {
        let probe = AttentionProbe {
            samples: 4,
            mean_t_steps: f64::NAN,
            normalised_entropy: vec![0.5, f64::NAN],
            min_normalised_entropy: vec![0.1, f64::NEG_INFINITY],
            max_weight: vec![0.9, 1.0],
            saturated_rows: vec![0.0, 1.0],
            score_range: vec![f64::INFINITY, 2.0],
            q_norm: vec![1.0, f64::INFINITY],
            k_norm: vec![1.0, 2.0],
            score_bound: vec![f64::INFINITY, 3.0],
            residual_norm: f64::INFINITY,
        };
        let line = probe_line(400, &probe);
        assert!(!line.contains("inf"), "{line}");
        assert!(!line.contains("NaN"), "{line}");
        // Parseable is the actual claim, so parse it rather than pattern-match.
        let trimmed = line.trim();
        assert!(trimmed.starts_with('{') && trimmed.ends_with('}'), "{line}");
        let commas_outside_arrays = {
            let mut depth = 0;
            let mut count = 0;
            for byte in trimmed.bytes() {
                match byte {
                    b'[' => depth += 1,
                    b']' => depth -= 1,
                    b',' if depth == 0 => count += 1,
                    _ => {}
                }
            }
            count
        };
        assert_eq!(depth_balanced(trimmed), 0, "unbalanced brackets: {line}");
        assert_eq!(commas_outside_arrays, 12, "field count changed: {line}");
        assert_eq!(line.matches("null").count(), 7, "{line}");
    }

    fn depth_balanced(text: &str) -> i32 {
        let mut depth = 0;
        for byte in text.bytes() {
            match byte {
                b'[' | b'{' => depth += 1,
                b']' | b'}' => depth -= 1,
                _ => {}
            }
        }
        depth
    }

    // --- `--numerics` --------------------------------------------------------

    #[test]
    fn numerics_defaults_to_exact_and_refuses_what_it_does_not_know() {
        assert_eq!(parse_numerics_flag(&[]), Ok(Numerics::Exact));
        assert_eq!(
            parse_numerics_flag(&owned(&["--epochs", "2", "--numerics", "exact"])),
            Ok(Numerics::Exact)
        );
        for bad in ["fast", "BLAS", "", "accelerate"] {
            let error = parse_numerics_flag(&owned(&["--numerics", bad])).expect_err(bad);
            assert!(error.contains("must be exact or blas"), "{bad:?}: {error}");
        }
        // A launcher whose command line lost the value must not get an exact
        // cell back by default.
        let error = parse_numerics_flag(&owned(&["--epochs", "2", "--numerics"]))
            .expect_err("a flag with no value");
        assert_eq!(error, "--numerics requires a value");
    }

    #[test]
    fn the_numerics_fields_of_an_exact_cell_are_one_appended_label() {
        assert_eq!(
            numerics_fields(Numerics::Exact).unwrap(),
            ",\"numerics\":\"exact\""
        );
    }

    /// `train-cell` reads the mode before it reads anything else, so a build
    /// that cannot honour `blas` refuses at once with the contract message and
    /// does not touch an event file.
    #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
    #[test]
    fn blas_without_the_feature_is_refused_before_anything_is_read() {
        let error = train_cell(&owned(&["--numerics", "blas"])).expect_err("must refuse");
        assert_eq!(
            error,
            "--numerics blas needs a build with the accelerate feature on macOS"
        );
        assert_eq!(
            numerics_fields(Numerics::Blas).unwrap_err(),
            "--numerics blas needs a build with the accelerate feature on macOS"
        );
    }

    /// A tiny end-to-end cell: `init` then `train-cell`, returning the cell
    /// text, the final-weights bytes and the numerics-flag arguments used.
    fn tiny_cell(directory: &Path, name: &str, arm: &str, numerics: &[&str]) -> (String, Vec<u8>) {
        fs::create_dir_all(directory).unwrap();
        let train = directory.join("train.bin");
        let test = directory.join("test.bin");
        write_event_cache(&train, 24);
        write_event_cache(&test, 12);
        let weights = directory.join(format!("{name}.w"));
        let orders = directory.join(format!("{name}.o"));
        let mut init_args = owned(&[
            "--n-inputs",
            "140",
            "--hidden",
            "8",
            "--classes",
            "4",
            "--seed",
            "5170001",
            "--epochs",
            "2",
            "--n-train",
            "24",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--arm",
            arm,
        ]);
        if arm.ends_with("+attn") {
            init_args.extend(owned(&["--attn-dim", "8", "--attn-layers", "2"]));
        }
        init(&init_args).unwrap();
        let out = directory.join(format!("{name}.json"));
        let final_weights = directory.join(format!("{name}.final"));
        let mut args = owned(&[
            "--train-events",
            train.to_str().unwrap(),
            "--test-events",
            test.to_str().unwrap(),
            "--contract",
            "published-2ms",
            "--geometry",
            "adjacent-sum-5",
            "--epochs",
            "2",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--arm",
            arm,
            "--save-final-weights",
            final_weights.to_str().unwrap(),
        ]);
        args.extend(owned(numerics));
        train_cell(&args).unwrap();
        (
            fs::read_to_string(&out).unwrap(),
            fs::read(&final_weights).unwrap(),
        )
    }

    /// An exact cell is the cell that was there before, plus one appended
    /// field: omitting the flag and spelling it out are the same cell.
    #[test]
    fn an_exact_cell_ends_in_the_numerics_label_and_is_the_same_with_or_without_the_flag() {
        let directory = std::env::temp_dir().join("shd-instrument-numerics-exact");
        let _ = fs::remove_dir_all(&directory);
        let (omitted, omitted_weights) = tiny_cell(&directory, "a", "ff+fixed+attn", &[]);
        let (spelled, spelled_weights) =
            tiny_cell(&directory, "b", "ff+fixed+attn", &["--numerics", "exact"]);
        assert!(
            omitted.trim_end().ends_with(",\"numerics\":\"exact\"}"),
            "{omitted}"
        );
        assert_eq!(omitted.matches("\"numerics\"").count(), 1);
        assert!(!omitted.contains("numerics_platform"), "{omitted}");
        assert_eq!(without_timings(&omitted), without_timings(&spelled));
        assert_eq!(omitted_weights, spelled_weights);
        assert!(!omitted_weights.is_empty());
    }

    /// Base arms never touch BLAS, so `--numerics blas` changes nothing about
    /// them but the recorded label: final weights are byte-identical and so is
    /// every measured field of the cell.
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    #[test]
    fn a_base_arm_is_byte_identical_in_both_modes() {
        let directory = std::env::temp_dir().join("shd-instrument-numerics-base");
        let _ = fs::remove_dir_all(&directory);
        for arm in ["ff+fixed", "ff+alif", "rec+fixed", "rec+alif"] {
            let (exact, exact_weights) = tiny_cell(&directory, &format!("{arm}-e"), arm, &[]);
            let (blas, blas_weights) = tiny_cell(
                &directory,
                &format!("{arm}-b"),
                arm,
                &["--numerics", "blas"],
            );
            assert_eq!(exact_weights, blas_weights, "{arm}: final weights differ");
            assert!(!exact_weights.is_empty());
            let exact_body = without_timings(&exact);
            let exact_body = exact_body.trim_end();
            let blas_body = without_timings(&blas);
            let blas_body = blas_body.trim_end();
            let exact_stem = exact_body
                .strip_suffix(",\"numerics\":\"exact\"}")
                .unwrap_or_else(|| panic!("{arm}: {exact_body}"));
            let blas_stem = blas_body.split(",\"numerics\":\"blas\"").next().unwrap();
            assert_eq!(exact_stem, blas_stem, "{arm}: measured fields differ");
            assert!(
                blas.contains(",\"numerics\":\"blas\",\"numerics_platform\":\"macOS "),
                "{blas}"
            );
        }
    }

    /// The attention arm in blas mode: a different corpus, so it is *not*
    /// required to match exact — but it must run, say so and where, and train to
    /// a finite result.
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    #[test]
    fn an_attention_cell_in_blas_mode_records_its_mode_and_platform() {
        let directory = std::env::temp_dir().join("shd-instrument-numerics-attn");
        let _ = fs::remove_dir_all(&directory);
        let (exact, exact_weights) = tiny_cell(&directory, "e", "ff+fixed+attn", &[]);
        let (blas, blas_weights) =
            tiny_cell(&directory, "b", "ff+fixed+attn", &["--numerics", "blas"]);
        let platform = binn_learn::numerics::platform_label().unwrap();
        assert!(
            blas.trim_end().ends_with(&format!(
                ",\"numerics\":\"blas\",\"numerics_platform\":\"{platform}\"}}"
            )),
            "{blas}"
        );
        assert!(blas.contains("\"non_finite_events\":0"), "{blas}");
        assert!(exact.contains("\"non_finite_events\":0"), "{exact}");
        assert_eq!(exact_weights.len(), blas_weights.len());
        assert_ne!(
            exact_weights, blas_weights,
            "blas reproduced the exact weights bit for bit: the blas path did not run"
        );
    }

    /// Thread-count and run-to-run determinism of the blas path, for every
    /// attention arm. `BLASSetThreading` is per thread, so a rayon worker that
    /// missed its pin would run a multithreaded GEMM whose partitioning depends
    /// on the machine's load; 1, 3 and 8 workers must give the same bits.
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    #[test]
    fn blas_is_bit_identical_across_thread_counts_and_runs() {
        let train: Vec<_> = (0..24).map(sample).collect();
        let indices: Vec<_> = (0..train.len()).collect();
        for arm in MatchedArm::ALL_ATTENTION {
            let exact = arm_weights(arm);
            let mut blas = exact.clone();
            assert_eq!(
                blas.set_numerics(Numerics::Blas),
                Ok(true),
                "{}",
                arm.label()
            );
            let run = |weights: &ShdArmWeights, threads: usize| {
                let weight_layout = ShdArmWeightLayout::prepare(weights);
                ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("thread pool")
                    .install(|| {
                        result_bits(ordered_sample_gradients(
                            weights,
                            &weight_layout,
                            &train,
                            &indices,
                            1.0,
                            binn_learn::MATCHED_PHYSICAL_TAU_MS,
                            None,
                        ))
                    })
            };
            let serial = run(&blas, 1);
            assert!(
                serial
                    .iter()
                    .any(|bits| bits.iter().any(|v| *v != 0 && *v != 0x8000_0000)),
                "{}: all-zero gradient",
                arm.label()
            );
            for threads in [1, 3, 8, 3, 8] {
                assert_eq!(
                    serial,
                    run(&blas, threads),
                    "{} differs at {threads} threads",
                    arm.label()
                );
            }
            assert_ne!(
                serial,
                run(&exact, 1),
                "{}: blas matched exact bit for bit; the blas path did not run",
                arm.label()
            );
        }
    }

    /// Selecting blas on a base arm reports that nothing was selected.
    #[test]
    fn a_base_arm_has_no_attention_to_select_numerics_for() {
        for arm in MatchedArm::ALL {
            let mut weights = arm_weights(arm);
            assert!(weights.attn.is_none());
            assert_eq!(
                weights.set_numerics(Numerics::Exact),
                Ok(false),
                "{}",
                arm.label()
            );
        }
    }

    #[test]
    fn locked_test_omits_test_accuracy_and_probes_validation_only() {
        let directory = std::env::temp_dir().join("shd-instrument-locked-test");
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        let train = directory.join("train.bin");
        let test = directory.join("test.bin");
        let speakers_path = directory.join("train.speakers");
        write_event_cache(&train, 24);
        write_event_cache(&test, 12);
        // 16 training samples (speaker 0), 8 validation samples (speaker 1)
        let speakers: Vec<u16> = (0..24).map(|i| if i < 16 { 0 } else { 1 }).collect();
        write_speaker_sidecar(&speakers_path, &speakers);

        let weights = directory.join("w.bin");
        let orders = directory.join("o.bin");
        let final_weights = directory.join("final.bin");
        let out = directory.join("cell.json");
        let probe_out = directory.join("probe.jsonl");

        init(&owned(&[
            "--n-inputs",
            "140",
            "--hidden",
            "8",
            "--classes",
            "4",
            "--seed",
            "5400001",
            "--epochs",
            "2",
            "--n-train",
            "16",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--arm",
            "ff+fixed+attn",
            "--attn-dim",
            "8",
            "--attn-layers",
            "2",
            "--attn-readout",
            "centered-position",
        ]))
        .unwrap();

        // Refused without --val-speakers.
        let no_val = train_cell(&owned(&[
            "--train-events",
            train.to_str().unwrap(),
            "--contract",
            "fixed-t124",
            "--geometry",
            "adjacent-sum-5",
            "--epochs",
            "2",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--locked-test",
        ]));
        assert!(no_val.is_err(), "locked-test must require --val-speakers");

        // Refused if --eval-test is passed during train-cell.
        let with_eval_flag = train_cell(&owned(&[
            "--train-events",
            train.to_str().unwrap(),
            "--contract",
            "fixed-t124",
            "--geometry",
            "adjacent-sum-5",
            "--epochs",
            "2",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--train-speakers",
            speakers_path.to_str().unwrap(),
            "--val-speakers",
            "1",
            "--locked-test",
            "--eval-test",
        ]));
        assert!(with_eval_flag.is_err(), "train-cell must block --eval-test");

        // Valid --locked-test run with --probe-epochs and --save-final-weights.
        train_cell(&owned(&[
            "--train-events",
            train.to_str().unwrap(),
            "--contract",
            "fixed-t124",
            "--geometry",
            "adjacent-sum-5",
            "--epochs",
            "2",
            "--weights",
            weights.to_str().unwrap(),
            "--orders",
            orders.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--arm",
            "ff+fixed+attn",
            "--train-speakers",
            speakers_path.to_str().unwrap(),
            "--val-speakers",
            "1",
            "--probe-epochs",
            "1,2",
            "--probe-out",
            probe_out.to_str().unwrap(),
            "--save-final-weights",
            final_weights.to_str().unwrap(),
            "--locked-test",
        ]))
        .unwrap();

        let cell = fs::read_to_string(&out).unwrap();
        assert!(cell.contains("\"test_locked\":true"), "{cell}");
        assert!(cell.contains("\"val_accuracy\":"), "{cell}");
        assert!(
            cell.contains("\"attn_readout\":\"centered-position\""),
            "{cell}"
        );
        assert!(cell.contains("\"contract\":\"fixed-t124\""), "{cell}");
        assert!(
            !cell.contains("\"accuracy\":"),
            "locked-test cell must not emit test accuracy: {cell}"
        );
        // Probe ran on &validation (8 samples), not &test (12 samples).
        let probes = fs::read_to_string(&probe_out).unwrap();
        assert_eq!(probes.lines().count(), 2);
        for line in probes.lines() {
            assert!(
                line.contains("\"samples\":8,"),
                "expected probe over 8 validation samples, got: {line}"
            );
        }

        // eval-test refuses without explicit --eval-test flag.
        let test_out = directory.join("test_eval.json");
        let missing_flag = eval_test(&owned(&[
            "--test-events",
            test.to_str().unwrap(),
            "--contract",
            "fixed-t124",
            "--geometry",
            "adjacent-sum-5",
            "--weights",
            final_weights.to_str().unwrap(),
            "--out",
            test_out.to_str().unwrap(),
        ]));
        assert!(missing_flag.is_err());

        // Single locked test pass succeeds with --eval-test.
        eval_test(&owned(&[
            "--test-events",
            test.to_str().unwrap(),
            "--contract",
            "fixed-t124",
            "--geometry",
            "adjacent-sum-5",
            "--weights",
            final_weights.to_str().unwrap(),
            "--out",
            test_out.to_str().unwrap(),
            "--eval-test",
        ]))
        .unwrap();
        let test_json = fs::read_to_string(&test_out).unwrap();
        assert!(
            test_json.contains("\"schema\":\"shd-eval-test-v1\""),
            "{test_json}"
        );
        assert!(test_json.contains("\"accuracy\":"), "{test_json}");
        assert!(test_json.contains("\"n_test\":12"), "{test_json}");

        // Second pass to the same output is refused.
        let second_pass = eval_test(&owned(&[
            "--test-events",
            test.to_str().unwrap(),
            "--contract",
            "fixed-t124",
            "--geometry",
            "adjacent-sum-5",
            "--weights",
            final_weights.to_str().unwrap(),
            "--out",
            test_out.to_str().unwrap(),
            "--eval-test",
        ]));
        assert!(
            second_pass.is_err(),
            "second eval-test pass must be refused"
        );
    }
}
