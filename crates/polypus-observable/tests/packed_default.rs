//! An observable that only reads bitstrings keeps working with packed counts:
//! the default `expectation_packed` hands it the same counts as text.

use std::collections::HashMap;
use std::sync::Mutex;

use polypus_observable::{CostObservable, ObservableError, PackedCounts};

/// Records every batch it is given and answers each candidate's total.
#[derive(Default)]
struct Recorder {
    batches: Mutex<Vec<Vec<HashMap<String, u64>>>>,
}

impl CostObservable for Recorder {
    fn expectation_batch(
        &self,
        counts: &[HashMap<String, u64>],
    ) -> Result<Vec<f64>, ObservableError> {
        self.batches.lock().unwrap().push(counts.to_vec());
        Ok(counts
            .iter()
            .map(|c| c.values().sum::<u64>() as f64)
            .collect())
    }
}

#[test]
fn the_default_converts_packed_counts_to_bitstrings_in_one_batch() {
    let recorder = Recorder::default();
    let batch = [
        PackedCounts::new(3, vec![(0b001, 4), (0b110, 2)]).unwrap(),
        PackedCounts::new(1, vec![(1, 5)]).unwrap(),
    ];
    assert_eq!(recorder.expectation_packed(&batch).unwrap(), [6.0, 5.0]);
    let text = vec![
        HashMap::from([("001".to_string(), 4), ("110".to_string(), 2)]),
        HashMap::from([("1".to_string(), 5)]),
    ];
    assert_eq!(*recorder.batches.lock().unwrap(), [text]);
}
