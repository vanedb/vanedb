//! Filtered `ApproxIndex` search reports `beam_capped` when it returned fewer
//! matches than exist, and not when a short result holds them all (#304).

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
    let search = |query: &[f32], ids: &[u64], ef: Option<usize>| {
        let mut params = SearchParams::new().filter(Filter::Allow(ids));
        if let Some(ef) = ef {
            params = params.ef_search(ef);
        }
        let found = index.search_filtered(query, K, &params).unwrap();
        assert!(found
            .results
            .iter()
            .all(|hit| ids.binary_search(&hit.id).is_ok()));
        found
    };

    let mut rng = Rng(QUERY_SEED);
    let mut short = 0usize;
    let mut small_short = 0usize;
    for _ in 0..QUERIES {
        let query = rng.vector(DIM);
        let found = search(&query, &allowed, None);
        assert_eq!(found.beam_capped, found.results.len() < K);
        short += usize::from(found.beam_capped);

        // Five matches can never fill `k`, so only a missing one counts.
        let few = search(&query, &small, None);
        assert_eq!(few.beam_capped, few.results.len() < small.len());
        small_short += usize::from(few.beam_capped);

        let filled = search(&query, &allowed, Some(500));
        assert_eq!(filled.results.len(), K);
        assert!(!filled.beam_capped);
    }
    // Both outcomes must occur, or the equalities above prove half as much.
    assert!((1..QUERIES).contains(&short), "short: {short}");
    assert!(small_short > 0, "small_short: {small_short}");

    let every = search(&rng.vector(DIM), &small, Some(N));
    assert_eq!(every.results.len(), small.len());
    assert!(!every.beam_capped);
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

/// The flag compares the result with the live matches, not with `k`: a filter
/// that matches nine ids and returns none of them has a capped beam even
/// though nine could never fill `k = 10`.
#[test]
fn every_filter_kind_reports_matches_the_beam_missed() {
    const COUNT: u64 = 3_000;
    let index = line_index(COUNT);
    // Tombstones match every filter below and must never count as live.
    let removed = [COUNT - 1, COUNT - 2];
    for id in removed {
        index.remove(id).unwrap();
    }

    for matching in [0u64, 1, 3, 9, 10, 20] {
        // The far end of the line from the query, out of a narrow beam's reach.
        let first = COUNT - 2 - matching;
        let allow: Vec<u64> = (first..COUNT).collect();
        let deny: Vec<u64> = (0..first).collect();
        let predicate = |id: u64| id >= first;
        let filters = [
            ("allow", Filter::Allow(&allow)),
            ("deny", Filter::Deny(&deny)),
            ("predicate", Filter::Predicate(&predicate)),
        ];
        for (kind, filter) in filters {
            let search = |ef: usize| {
                let params = SearchParams::new().filter(filter).ef_search(ef);
                index.search_filtered(&[0.0], K, &params).unwrap()
            };
            let narrow = search(K);
            assert_eq!(narrow.results.len(), 0, "{kind}, {matching} matching");
            assert_eq!(narrow.beam_capped, matching > 0, "{kind}, {matching}");

            let wide = search(COUNT as usize);
            assert_eq!(
                wide.results.len(),
                K.min(matching as usize),
                "{kind}, {matching} matching"
            );
            assert!(!wide.beam_capped, "{kind}, {matching} matching");
        }
    }
}

/// A partly filled result: the beam reached the near matches and not the far.
#[test]
fn a_partial_result_is_capped_only_while_a_match_is_missing() {
    let index = line_index(3_000);
    let near = [0u64, 1, 2];
    let near_and_far = [0u64, 1, 2, 2_999];
    let search = |ids: &[u64]| {
        let params = SearchParams::new().filter(Filter::Allow(ids)).ef_search(K);
        index.search_filtered(&[0.0], K, &params).unwrap()
    };

    let complete = search(&near);
    assert_eq!(complete.results.len(), 3);
    assert!(!complete.beam_capped);

    let partial = search(&near_and_far);
    assert_eq!(partial.results.len(), 3);
    assert!(partial.beam_capped);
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
