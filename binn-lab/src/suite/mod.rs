//! Cross-domain BINN benchmark suite runner, declarative manifest loader,
//! versioned JSON SOTA registry, and unified scorecard emitter.

pub mod adapters;
pub mod cli;
pub mod json;
pub mod manifest;
pub mod scorecard;
pub mod sota;

pub use cli::{parse_args, run_from_args, run_suite, validate_out_dir, SuiteCliArgs};
pub use manifest::{DomainSpec, SuiteManifest, SUITE_HASH_PREFIX};
pub use scorecard::{Scorecard, ScorecardRow};
pub use sota::{SotaEntry, SotaRegistry, PRIORITY_DOMAINS};
