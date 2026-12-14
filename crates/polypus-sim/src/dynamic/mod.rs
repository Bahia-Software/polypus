//! Native execution of dynamic circuits (mid-circuit measurement, reset and
//! single-bit feedforward) by branch splitting.

// Task 6 (the branch engine) is the first caller.
#[allow(dead_code)]
pub(crate) mod plan;
