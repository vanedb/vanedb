//! Filtered `ApproxIndex` search reports `beam_capped` when a short result
//! is the beam giving up, not a small match set (#304).

use vanedb::{ApproxIndex, Filter, Metric, SearchParams};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn vector(&mut self, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| self.unit()).collect()
    }
}

const N: usize = 20_000;
const DIM: usize = 32;
const K: usize = 10;
const QUERIES: usize = 200;
const SEED: u64 = 42;
const QUERY_SEED: u64 = 0xC0FF_EE00_D15E_A5E5;

fn build() -> ApproxIndex {
    let mut rng = Rng(SEED);
    let index = ApproxIndex::builder(DIM, Metric::L2)
        .capacity(N)
        .m(16)
        .ef_construction(200)
        .seed(SEED)
        .build()
        .unwrap();
    let ids: Vec<u64> = (0..N as u64).collect();
    let mut data = Vec::with_capacity(N * DIM);
    for _ in 0..N {
        data.extend(rng.vector(DIM));
    }
    index.add_batch(&ids, &data).unwrap();
    index
}

fn allowed_every(step: usize) -> Vec<u64> {
    (0..N as u64).step_by(step).collect()
}

#[test]
fn short_filtered_results_distinguish_a_capped_beam_from_a_small_match_set() {
    let index = build();
    let allowed = allowed_every(500);
    assert_eq!(allowed.len(), 40);
    let small: Vec<u64> = allowed.iter().copied().take(5).collect();
    let params = SearchParams::new().filter(Filter::Allow(&allowed));
    let small_params = SearchParams::new().filter(Filter::Allow(&small));
    let wide = SearchParams::new()
        .filter(Filter::Allow(&allowed))
        .ef_search(500);

    let mut rng = Rng(QUERY_SEED);
    let mut short_capped = 0usize;
    let mut wide_short = 0usize;
    for _ in 0..QUERIES {
        let query = rng.vector(DIM);
        let found = index.search_filtered(&query, K, &params).unwrap();
        assert!(found
            .results
            .iter()
            .all(|hit| allowed.binary_search(&hit.id).is_ok()));
        if found.results.len() < K {
            assert!(
                found.beam_capped,
                "a short result with {} matching ids must report beam_capped",
                allowed.len()
            );
            short_capped += 1;
        } else {
            assert!(!found.beam_capped);
        }

        let few = index.search_filtered(&query, K, &small_params).unwrap();
        assert!(few.results.len() < K);
        assert!(
            !few.beam_capped,
            "a filter that matches fewer than k ids must report beam_capped == false"
        );

        let filled = index.search_filtered(&query, K, &wide).unwrap();
        if filled.results.len() < K {
            wide_short += 1;
        }
        assert!(!filled.beam_capped || filled.results.len() < K);
        if filled.results.len() == K {
            assert!(!filled.beam_capped);
        }
    }

    eprintln!("default beam short results: {short_capped}/{QUERIES}");
    assert_eq!(
        wide_short, 0,
        "ef_search = 500 must fill k on every query of this fixture"
    );
}

fn line_index(n: u64) -> ApproxIndex {
    let index = ApproxIndex::builder(1, Metric::L2)
        .seed(SEED)
        .build()
        .unwrap();
    for id in 0..n {
        index.add(id, &[id as f32]).unwrap();
    }
    index
}

#[test]
fn empty_filtered_search_reports_beam_capped_false() {
    let index = ApproxIndex::builder(1, Metric::L2).build().unwrap();
    let allowed = [1];
    let found = index
        .search_filtered(
            &[0.0],
            1,
            &SearchParams::new().filter(Filter::Allow(&allowed)),
        )
        .unwrap();
    assert!(found.results.is_empty());
    assert!(!found.beam_capped);
}

#[test]
fn deny_and_predicate_filters_report_beam_capped_from_live_match_counts() {
    let index = line_index(32);
    index.remove(3).unwrap();

    let deny_few: Vec<u64> = (0..32).filter(|&id| id != 3 && id != 31).collect();
    let few = index
        .search_filtered(
            &[0.0],
            2,
            &SearchParams::new()
                .filter(Filter::Deny(&deny_few))
                .ef_search(2)
                .max_ef_search(2),
        )
        .unwrap();
    assert!(few.results.len() < 2);
    assert!(!few.beam_capped);

    let deny_none: [u64; 0] = [];
    let capped = index
        .search_filtered(
            &[0.0],
            10,
            &SearchParams::new()
                .filter(Filter::Deny(&deny_none))
                .ef_search(2)
                .max_ef_search(2),
        )
        .unwrap();
    if capped.results.len() < 10 {
        assert!(capped.beam_capped);
    }

    let pred_few = |id: u64| id == 31;
    let few_pred = index
        .search_filtered(
            &[0.0],
            2,
            &SearchParams::new()
                .filter(Filter::Predicate(&pred_few))
                .ef_search(2)
                .max_ef_search(2),
        )
        .unwrap();
    assert!(few_pred.results.len() < 2);
    assert!(!few_pred.beam_capped);

    let pred_many = |id: u64| id >= 16;
    let many_pred = index
        .search_filtered(
            &[0.0],
            10,
            &SearchParams::new()
                .filter(Filter::Predicate(&pred_many))
                .ef_search(2)
                .max_ef_search(2),
        )
        .unwrap();
    if many_pred.results.len() < 10 {
        assert!(many_pred.beam_capped);
    }

    let allow_missing = [3, 99, 100];
    let missing = index
        .search_filtered(
            &[0.0],
            2,
            &SearchParams::new()
                .filter(Filter::Allow(&allow_missing))
                .ef_search(2)
                .max_ef_search(2),
        )
        .unwrap();
    assert!(missing.results.len() < 2);
    assert!(!missing.beam_capped);
}

#[test]
fn unfiltered_search_filtered_never_reports_beam_capped() {
    let index = ApproxIndex::builder(2, Metric::L2)
        .seed(SEED)
        .build()
        .unwrap();
    index.add(1, &[0.0, 0.0]).unwrap();
    let found = index
        .search_filtered(&[0.0, 0.0], 10, &SearchParams::new())
        .unwrap();
    assert_eq!(found.results.len(), 1);
    assert!(!found.beam_capped);
}
