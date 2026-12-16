//! Teacher-free learned local updates for BINN-Hybrid.
//!
//! This crate deliberately has no dependency on `binn-hybrid-lab`. Teacher
//! construction and distillation belong to the training-only lab crate.

#![deny(unsafe_code)]

use std::fmt::{Display, Formatter};
use std::str::FromStr;

use binn_engine::Engine;

pub const FEATURE_SCHEMA_VERSION: u32 = 2;
pub const CREDIT_FEATURE_COUNT: usize = 15;
const ARTIFACT_FORMAT: &str = "binn-hybrid-credit-head-v2";
const DEFAULT_ANCHOR_STRENGTH: f32 = 0.25;
const MAX_ADAPT_STEP: f32 = 0.05;

/// Credit resolution selected by the H0 feasibility gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditGranularity {
    PostSynaptic,
    PerSynapse,
}

impl CreditGranularity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PostSynaptic => "post-synaptic",
            Self::PerSynapse => "per-synapse",
        }
    }
}

impl FromStr for CreditGranularity {
    type Err = ArtifactError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "post-synaptic" => Ok(Self::PostSynaptic),
            "per-synapse" => Ok(Self::PerSynapse),
            _ => Err(ArtifactError::InvalidField("granularity")),
        }
    }
}

/// Causal information available at a synapse when an online update is made.
///
/// Labels, teacher deltas, future activity, and intermediate task targets are
/// intentionally absent.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CreditFeatures {
    pub pre_trace: f32,
    pub post_trace: f32,
    pub eligibility: f32,
    pub weight: f32,
    pub pre_membrane: f32,
    pub post_membrane: f32,
    pub pre_threshold: f32,
    pub post_threshold: f32,
    pub pre_activity: f32,
    pub post_activity: f32,
    pub structural_id: u32,
    pub broadcast_reward: Option<f32>,
    /// Membrane margin between the k-WTA winner and this postsynaptic cell (0.0 for winners).
    pub candidate_margin: f32,
}

impl CreditFeatures {
    pub fn values(self) -> [f32; CREDIT_FEATURE_COUNT] {
        let reward = self.broadcast_reward.unwrap_or(0.0);
        [
            self.pre_trace,
            self.post_trace,
            self.eligibility,
            self.weight,
            self.pre_membrane,
            self.post_membrane,
            self.pre_threshold,
            self.post_threshold,
            self.pre_activity,
            self.post_activity,
            normalize_structural_id(self.structural_id),
            reward,
            self.candidate_margin,
            self.eligibility * reward,
            self.candidate_margin * reward,
        ]
    }

    pub fn all_finite(self) -> bool {
        self.values().into_iter().all(f32::is_finite)
    }
}

fn normalize_structural_id(value: u32) -> f32 {
    let folded = (value ^ (value >> 16)) & 0xffff;
    folded as f32 / u16::MAX as f32 * 2.0 - 1.0
}

/// Frozen, checksummed student parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct CreditHeadArtifact {
    pub feature_schema_version: u32,
    pub topology_signature: u64,
    pub granularity: CreditGranularity,
    pub teacher_protocol_hash: u64,
    pub training_seed_hash: u64,
    pub coefficients: [f32; CREDIT_FEATURE_COUNT],
    pub bias: f32,
    pub anchor_coefficients: [f32; CREDIT_FEATURE_COUNT],
    pub anchor_bias: f32,
    pub output_scale: f32,
    pub checksum: u64,
}

impl CreditHeadArtifact {
    pub fn new(
        topology_signature: u64,
        granularity: CreditGranularity,
        teacher_protocol_hash: u64,
        training_seed_hash: u64,
        coefficients: [f32; CREDIT_FEATURE_COUNT],
        bias: f32,
        output_scale: f32,
    ) -> Result<Self, ArtifactError> {
        if !coefficients.into_iter().all(f32::is_finite)
            || !bias.is_finite()
            || !output_scale.is_finite()
            || output_scale <= 0.0
        {
            return Err(ArtifactError::NonFinite);
        }
        let mut artifact = Self {
            feature_schema_version: FEATURE_SCHEMA_VERSION,
            topology_signature,
            granularity,
            teacher_protocol_hash,
            training_seed_hash,
            coefficients,
            bias,
            anchor_coefficients: coefficients,
            anchor_bias: bias,
            output_scale,
            checksum: 0,
        };
        artifact.checksum = artifact.computed_checksum();
        Ok(artifact)
    }

    pub fn verify(&self) -> Result<(), ArtifactError> {
        if self.feature_schema_version != FEATURE_SCHEMA_VERSION {
            return Err(ArtifactError::SchemaMismatch {
                expected: FEATURE_SCHEMA_VERSION,
                actual: self.feature_schema_version,
            });
        }
        if !self.coefficients.into_iter().all(f32::is_finite)
            || !self.bias.is_finite()
            || !self.anchor_coefficients.into_iter().all(f32::is_finite)
            || !self.anchor_bias.is_finite()
            || !self.output_scale.is_finite()
            || self.output_scale <= 0.0
        {
            return Err(ArtifactError::NonFinite);
        }
        let actual = self.computed_checksum();
        if actual != self.checksum {
            return Err(ArtifactError::ChecksumMismatch {
                expected: self.checksum,
                actual,
            });
        }
        Ok(())
    }

    pub fn computed_checksum(&self) -> u64 {
        fnv1a64(self.canonical_body().as_bytes())
    }

    fn canonical_body(&self) -> String {
        let coefficients = self
            .coefficients
            .iter()
            .map(|value| format!("{:08x}", value.to_bits()))
            .collect::<Vec<_>>()
            .join(",");
        let anchor_coefficients = self
            .anchor_coefficients
            .iter()
            .map(|value| format!("{:08x}", value.to_bits()))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "format={ARTIFACT_FORMAT}\n\
             feature_schema_version={}\n\
             topology_signature={:016x}\n\
             granularity={}\n\
             teacher_protocol_hash={:016x}\n\
             training_seed_hash={:016x}\n\
             coefficients={coefficients}\n\
             bias={:08x}\n\
             anchor_coefficients={anchor_coefficients}\n\
             anchor_bias={:08x}\n\
             output_scale={:08x}\n",
            self.feature_schema_version,
            self.topology_signature,
            self.granularity.as_str(),
            self.teacher_protocol_hash,
            self.training_seed_hash,
            self.bias.to_bits(),
            self.anchor_bias.to_bits(),
            self.output_scale.to_bits(),
        )
    }

    pub fn encode(&self) -> Result<String, ArtifactError> {
        self.verify()?;
        Ok(format!(
            "{}checksum={:016x}\n",
            self.canonical_body(),
            self.checksum
        ))
    }

    pub fn decode(text: &str) -> Result<Self, ArtifactError> {
        let mut fields = std::collections::BTreeMap::new();
        for line in text.lines() {
            let (key, value) = line.split_once('=').ok_or(ArtifactError::MalformedLine)?;
            if fields.insert(key, value).is_some() {
                return Err(ArtifactError::DuplicateField);
            }
        }
        if fields.get("format").copied() != Some(ARTIFACT_FORMAT) {
            return Err(ArtifactError::InvalidField("format"));
        }
        for key in fields.keys().copied() {
            if !matches!(
                key,
                "format"
                    | "feature_schema_version"
                    | "topology_signature"
                    | "granularity"
                    | "teacher_protocol_hash"
                    | "training_seed_hash"
                    | "coefficients"
                    | "bias"
                    | "anchor_coefficients"
                    | "anchor_bias"
                    | "output_scale"
                    | "checksum"
            ) {
                return Err(ArtifactError::UnknownField);
            }
        }
        let feature_schema_version = parse_u32(&fields, "feature_schema_version")?;
        let topology_signature = parse_hex_u64(&fields, "topology_signature")?;
        let granularity = required(&fields, "granularity")?.parse()?;
        let teacher_protocol_hash = parse_hex_u64(&fields, "teacher_protocol_hash")?;
        let training_seed_hash = parse_hex_u64(&fields, "training_seed_hash")?;
        let coefficients = parse_coefficient_array(&fields, "coefficients")?;
        let bias = f32::from_bits(parse_hex_u32_value(required(&fields, "bias")?, "bias")?);
        let anchor_coefficients = parse_coefficient_array(&fields, "anchor_coefficients")?;
        let anchor_bias = f32::from_bits(parse_hex_u32_value(
            required(&fields, "anchor_bias")?,
            "anchor_bias",
        )?);
        let output_scale = f32::from_bits(parse_hex_u32_value(
            required(&fields, "output_scale")?,
            "output_scale",
        )?);
        let checksum = parse_hex_u64(&fields, "checksum")?;
        let artifact = Self {
            feature_schema_version,
            topology_signature,
            granularity,
            teacher_protocol_hash,
            training_seed_hash,
            coefficients,
            bias,
            anchor_coefficients,
            anchor_bias,
            output_scale,
            checksum,
        };
        artifact.verify()?;
        Ok(artifact)
    }
}

impl Display for CreditHeadArtifact {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self.encode() {
            Ok(encoded) => formatter.write_str(&encoded),
            Err(_) => formatter.write_str("<invalid BINN-Hybrid artifact>"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArtifactError {
    MalformedLine,
    DuplicateField,
    UnknownField,
    MissingField(&'static str),
    InvalidField(&'static str),
    NonFinite,
    SchemaMismatch { expected: u32, actual: u32 },
    TopologyMismatch { expected: u64, actual: u64 },
    ChecksumMismatch { expected: u64, actual: u64 },
    EdgeOutOfBounds { edge: usize, len: usize },
}

impl Display for ArtifactError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ArtifactError {}

/// Runtime-only learner. It cannot construct or call a teacher.
#[derive(Clone, Debug)]
pub struct HybridLearner {
    artifact: CreditHeadArtifact,
}

impl HybridLearner {
    pub fn load(
        artifact: CreditHeadArtifact,
        topology_signature: u64,
    ) -> Result<Self, ArtifactError> {
        artifact.verify()?;
        if artifact.topology_signature != topology_signature {
            return Err(ArtifactError::TopologyMismatch {
                expected: artifact.topology_signature,
                actual: topology_signature,
            });
        }
        Ok(Self { artifact })
    }

    pub fn artifact(&self) -> &CreditHeadArtifact {
        &self.artifact
    }

    pub fn predict_delta(&self, features: CreditFeatures) -> Result<f32, ArtifactError> {
        if !features.all_finite() {
            return Err(ArtifactError::NonFinite);
        }
        let activation = self
            .artifact
            .coefficients
            .into_iter()
            .zip(features.values())
            .fold(self.artifact.bias, |sum, (coefficient, value)| {
                sum + coefficient * value
            });
        Ok(activation.tanh() * self.artifact.output_scale)
    }

    pub fn apply_edge(
        &self,
        engine: &mut Engine,
        edge: usize,
        features: CreditFeatures,
    ) -> Result<f32, ArtifactError> {
        if edge >= engine.edge_w.len() {
            return Err(ArtifactError::EdgeOutOfBounds {
                edge,
                len: engine.edge_w.len(),
            });
        }
        let delta = self.predict_delta(features)?;
        let updated = (engine.edge_w[edge] + delta).clamp(-8.0, 8.0);
        engine.edge_w[edge] = updated;
        engine.syn.set_weight_keeping_delay(edge, updated);
        Ok(delta)
    }

    /// Reward-only online adaptation of the frozen head, anchored to the
    /// distilled parameters via an elastic penalty and bounded step size.
    ///
    /// No label or teacher target is accepted by this interface.
    pub fn adapt_from_reward(
        &mut self,
        features: CreditFeatures,
        reward: f32,
        eta: f32,
    ) -> Result<(), ArtifactError> {
        self.adapt_from_reward_with_anchor(
            features,
            reward,
            eta,
            DEFAULT_ANCHOR_STRENGTH,
            MAX_ADAPT_STEP,
        )
    }

    /// Reward-only online adaptation with explicit elastic anchor strength and
    /// per-parameter step bound.
    pub fn adapt_from_reward_with_anchor(
        &mut self,
        features: CreditFeatures,
        reward: f32,
        eta: f32,
        anchor_strength: f32,
        max_step: f32,
    ) -> Result<(), ArtifactError> {
        if !reward.is_finite()
            || !eta.is_finite()
            || eta < 0.0
            || !anchor_strength.is_finite()
            || anchor_strength < 0.0
            || !max_step.is_finite()
            || max_step < 0.0
            || !features.all_finite()
        {
            return Err(ArtifactError::NonFinite);
        }
        let values = features.values();
        let activation = self
            .artifact
            .coefficients
            .into_iter()
            .zip(values)
            .fold(self.artifact.bias, |sum, (coefficient, value)| {
                sum + coefficient * value
            });
        let tanh_a = activation.tanh();
        let deriv = 1.0 - tanh_a * tanh_a;
        let reward_signal = reward.clamp(-1.0, 1.0) * tanh_a * deriv;
        for ((coefficient, &anchor), value) in self
            .artifact
            .coefficients
            .iter_mut()
            .zip(&self.artifact.anchor_coefficients)
            .zip(values)
        {
            let elastic = -anchor_strength * (*coefficient - anchor);
            let step = (eta * (reward_signal * value + elastic)).clamp(-max_step, max_step);
            *coefficient += step;
        }
        let bias_elastic = -anchor_strength * (self.artifact.bias - self.artifact.anchor_bias);
        let bias_step = (eta * (reward_signal + bias_elastic)).clamp(-max_step, max_step);
        self.artifact.bias += bias_step;
        self.artifact.checksum = self.artifact.computed_checksum();
        Ok(())
    }
}

pub fn topology_signature(engine: &Engine) -> u64 {
    let mut bytes = Vec::with_capacity((engine.conn.row_ptr.len() + engine.conn.col.len()) * 8);
    for &value in &engine.conn.row_ptr {
        bytes.extend_from_slice(&(value as u64).to_le_bytes());
    }
    for &value in &engine.conn.col {
        bytes.extend_from_slice(&u64::from(value).to_le_bytes());
    }
    fnv1a64(&bytes)
}

pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn required<'a>(
    fields: &'a std::collections::BTreeMap<&str, &str>,
    field: &'static str,
) -> Result<&'a str, ArtifactError> {
    fields
        .get(field)
        .copied()
        .ok_or(ArtifactError::MissingField(field))
}

fn parse_u32(
    fields: &std::collections::BTreeMap<&str, &str>,
    field: &'static str,
) -> Result<u32, ArtifactError> {
    required(fields, field)?
        .parse()
        .map_err(|_| ArtifactError::InvalidField(field))
}

fn parse_hex_u64(
    fields: &std::collections::BTreeMap<&str, &str>,
    field: &'static str,
) -> Result<u64, ArtifactError> {
    u64::from_str_radix(required(fields, field)?, 16)
        .map_err(|_| ArtifactError::InvalidField(field))
}

fn parse_hex_u32_value(value: &str, field: &'static str) -> Result<u32, ArtifactError> {
    u32::from_str_radix(value, 16).map_err(|_| ArtifactError::InvalidField(field))
}

fn parse_coefficient_array(
    fields: &std::collections::BTreeMap<&str, &str>,
    field: &'static str,
) -> Result<[f32; CREDIT_FEATURE_COUNT], ArtifactError> {
    let raw = required(fields, field)?;
    let words = raw.split(',').collect::<Vec<_>>();
    if words.len() != CREDIT_FEATURE_COUNT {
        return Err(ArtifactError::InvalidField(field));
    }
    let mut values = [0.0; CREDIT_FEATURE_COUNT];
    for (slot, word) in values.iter_mut().zip(words) {
        *slot = f32::from_bits(parse_hex_u32_value(word, field)?);
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use binn_engine::Engine;

    fn artifact() -> CreditHeadArtifact {
        CreditHeadArtifact::new(
            7,
            CreditGranularity::PerSynapse,
            11,
            13,
            [0.1; CREDIT_FEATURE_COUNT],
            -0.25,
            0.5,
        )
        .expect("artifact")
    }

    #[test]
    fn artifact_round_trip_is_exact() {
        let artifact = artifact();
        let encoded = artifact.encode().expect("encode");
        assert_eq!(CreditHeadArtifact::decode(&encoded), Ok(artifact));
    }

    #[test]
    fn artifact_rejects_tampering() {
        let encoded = artifact().encode().expect("encode");
        let tampered = encoded.replace("bias=be800000", "bias=00000000");
        assert!(matches!(
            CreditHeadArtifact::decode(&tampered),
            Err(ArtifactError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn artifact_rejects_unknown_and_duplicate_fields() {
        let encoded = artifact().encode().expect("encode");
        let unknown = format!("{encoded}future_field=1\n");
        assert_eq!(
            CreditHeadArtifact::decode(&unknown),
            Err(ArtifactError::UnknownField)
        );
        let duplicate = format!("{encoded}bias=00000000\n");
        assert_eq!(
            CreditHeadArtifact::decode(&duplicate),
            Err(ArtifactError::DuplicateField)
        );
    }

    #[test]
    fn topology_mismatch_is_rejected() {
        assert!(matches!(
            HybridLearner::load(artifact(), 8),
            Err(ArtifactError::TopologyMismatch { .. })
        ));
    }

    #[test]
    fn runtime_update_changes_engine_and_synapse_together() {
        let mut engine = Engine::with_cells(2);
        engine.set_connectivity(binn_core_for_test::one_edge(), vec![0.25]);
        let signature = topology_signature(&engine);
        let artifact = CreditHeadArtifact::new(
            signature,
            CreditGranularity::PerSynapse,
            1,
            2,
            [0.2; CREDIT_FEATURE_COUNT],
            0.0,
            0.1,
        )
        .expect("artifact");
        let learner = HybridLearner::load(artifact, signature).expect("load");
        let delta = learner
            .apply_edge(
                &mut engine,
                0,
                CreditFeatures {
                    eligibility: 1.0,
                    broadcast_reward: Some(1.0),
                    ..CreditFeatures::default()
                },
            )
            .expect("apply");
        assert!(delta > 0.0);
        assert_eq!(engine.edge_w[0], engine.syn.as_slice()[0].weight);
    }

    #[test]
    fn topology_signature_ignores_weights_but_rejects_edge_changes() {
        let mut a = Engine::with_cells(3);
        a.set_connectivity(
            binn_core::Csr::from_adjacency(&[vec![1], vec![2], vec![]]),
            vec![0.1, 0.2],
        );
        let mut same_edges = Engine::with_cells(3);
        same_edges.set_connectivity(
            binn_core::Csr::from_adjacency(&[vec![1], vec![2], vec![]]),
            vec![-7.0, 3.5],
        );
        let mut changed_edges = Engine::with_cells(3);
        changed_edges.set_connectivity(
            binn_core::Csr::from_adjacency(&[vec![2], vec![2], vec![]]),
            vec![0.1, 0.2],
        );
        assert_eq!(topology_signature(&a), topology_signature(&same_edges));
        assert_ne!(topology_signature(&a), topology_signature(&changed_edges));
    }

    #[test]
    fn adapt_from_reward_preserves_distilled_anchor_under_zero_and_positive_reward() {
        let mut distilled = [0.0f32; CREDIT_FEATURE_COUNT];
        distilled[0] = 0.65; // pre_trace
        distilled[2] = -0.35; // eligibility (deliberately negative to catch regression to reward*elig)
        distilled[5] = 0.45; // post_membrane
        distilled[12] = -0.50; // candidate_margin
        let original = CreditHeadArtifact::new(
            7,
            CreditGranularity::PerSynapse,
            11,
            13,
            distilled,
            0.15,
            0.25,
        )
        .expect("artifact");
        let features = CreditFeatures {
            pre_trace: 0.9,
            eligibility: 1.0,
            post_membrane: 0.8,
            candidate_margin: 0.2,
            broadcast_reward: Some(1.0),
            ..CreditFeatures::default()
        };

        // Zero reward must leave anchored distilled parameters bit-identical.
        let mut zero_learner = HybridLearner::load(original.clone(), 7).expect("load");
        for _ in 0..50 {
            zero_learner
                .adapt_from_reward(features, 0.0, 0.05)
                .expect("adapt zero");
        }
        assert_eq!(zero_learner.artifact().coefficients, original.coefficients);
        assert_eq!(zero_learner.artifact().bias, original.bias);
        assert!(zero_learner.artifact().verify().is_ok());

        // Positive reward must keep coefficients anchored and NOT collapse to reward*eligibility.
        let mut pos_learner = HybridLearner::load(original.clone(), 7).expect("load");
        let initial_pred = pos_learner.predict_delta(features).expect("pred");
        for _ in 0..100 {
            pos_learner
                .adapt_from_reward(features, 1.0, 0.05)
                .expect("adapt positive");
        }
        let adapted = pos_learner.artifact();
        assert_eq!(adapted.anchor_coefficients, original.coefficients);
        assert_eq!(adapted.anchor_bias, original.bias);
        assert!(adapted.verify().is_ok());
        let round_trip = CreditHeadArtifact::decode(&adapted.encode().expect("encode"))
            .expect("decode round trip");
        assert_eq!(&round_trip, adapted);
        // Distilled non-eligibility structure stays intact and close to anchor.
        assert!(adapted.coefficients[0] > 0.5);
        assert!(adapted.coefficients[5] > 0.35);
        assert!(adapted.coefficients[12] < -0.35);
        let max_drift = adapted
            .coefficients
            .iter()
            .zip(&original.coefficients)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_drift < 1.5,
            "coefficients drifted too far from distilled anchor: {max_drift}"
        );
        let final_pred = pos_learner.predict_delta(features).expect("final pred");
        assert_eq!(initial_pred.signum(), final_pred.signum());
    }

    #[test]
    fn gc3_same_seed_identical_student_adaptation_fingerprint() {
        let run = |seed: u64| -> u64 {
            let mut rng = binn_core::Rng::new(seed);
            let mut coeffs = [0.0f32; CREDIT_FEATURE_COUNT];
            for c in &mut coeffs {
                *c = rng.next_f32() * 2.0 - 1.0;
            }
            let art = CreditHeadArtifact::new(
                42,
                CreditGranularity::PerSynapse,
                99,
                seed,
                coeffs,
                0.1,
                0.2,
            )
            .expect("artifact");
            let mut learner = HybridLearner::load(art, 42).expect("load");
            for _ in 0..32 {
                let reward = if rng.next_f32() >= 0.5 { 1.0 } else { -1.0 };
                let f = CreditFeatures {
                    pre_trace: rng.next_f32(),
                    post_trace: rng.next_f32(),
                    eligibility: rng.next_f32(),
                    weight: rng.next_f32() - 0.5,
                    candidate_margin: rng.next_f32(),
                    broadcast_reward: Some(reward),
                    ..CreditFeatures::default()
                };
                learner.adapt_from_reward(f, reward, 0.02).expect("adapt");
            }
            learner.artifact().checksum
        };
        assert_eq!(run(0x5eed_c0de), run(0x5eed_c0de));
        assert_ne!(run(0x5eed_c0de), run(0x5eed_c0df));
    }

    mod binn_core_for_test {
        pub fn one_edge() -> binn_core::Csr {
            binn_core::Csr::from_adjacency(&[vec![1], vec![]])
        }
    }
}
