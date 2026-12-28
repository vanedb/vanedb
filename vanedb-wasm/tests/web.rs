use vanedb_wasm::*;
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

/// A vector argument as JavaScript hands it over: a `Float32Array`.
fn v(values: &[f32]) -> JsValue {
    js_sys::Float32Array::from(values).into()
}

#[wasm_bindgen_test]
fn test_version() {
    // Compared against the same source as the binding, so the two cannot
    // drift apart the way a pair of literals did.
    assert_eq!(version(), env!("CARGO_PKG_VERSION"));
}

#[wasm_bindgen_test]
fn test_vector_store_basic() {
    let store = WasmStore::new(&JsValue::from(3.0), &JsValue::from_str("l2")).unwrap();
    store
        .add(&JsValue::from(1u64), &v(&[1.0, 0.0, 0.0]))
        .unwrap();
    store
        .add(&JsValue::from(2u64), &v(&[0.0, 1.0, 0.0]))
        .unwrap();
    assert_eq!(store.size().unwrap(), 2);
    assert_eq!(store.dimension(), 3);
    assert!(store.contains(&JsValue::from(1u64)).unwrap());
    assert!(!store.contains(&JsValue::from(99u64)).unwrap());
}

#[wasm_bindgen_test]
fn test_vector_store_search() {
    let store = WasmStore::new(&JsValue::from(2.0), &JsValue::from_str("l2")).unwrap();
    store.add(&JsValue::from(1u64), &v(&[0.0, 0.0])).unwrap();
    store.add(&JsValue::from(2u64), &v(&[1.0, 0.0])).unwrap();
    store.add(&JsValue::from(3u64), &v(&[10.0, 10.0])).unwrap();

    let hits = store
        .search(&v(&[0.0, 0.1]), &JsValue::from(2.0), None)
        .unwrap();
    assert_eq!(hits.length(), 2);
    assert_eq!(hits.distances().len(), 2);
    assert_eq!(hits.ids()[0], 1); // closest
}

#[wasm_bindgen_test]
fn test_hnsw_basic() {
    let idx = WasmIndex::new(
        &JsValue::from(3.0),
        &JsValue::from_str("l2"),
        &JsValue::from(100.0),
        &JsValue::from(16.0),
        &JsValue::from(200.0),
        None,
    )
    .unwrap();
    idx.add(&JsValue::from(1u64), &v(&[1.0, 0.0, 0.0])).unwrap();
    idx.add(&JsValue::from(2u64), &v(&[0.0, 1.0, 0.0])).unwrap();
    assert_eq!(idx.size().unwrap(), 2);
    assert!(idx.contains(&JsValue::from(1u64)).unwrap());
}

#[wasm_bindgen_test]
fn test_hnsw_search() {
    let idx = WasmIndex::new(
        &JsValue::from(3.0),
        &JsValue::from_str("l2"),
        &JsValue::from(100.0),
        &JsValue::from(16.0),
        &JsValue::from(200.0),
        None,
    )
    .unwrap();
    idx.add(&JsValue::from(1u64), &v(&[0.0, 0.0, 0.0])).unwrap();
    idx.add(&JsValue::from(2u64), &v(&[10.0, 10.0, 10.0]))
        .unwrap();

    let hits = idx
        .search(&v(&[0.0, 0.0, 0.0]), &JsValue::from(1.0), None)
        .unwrap();
    assert_eq!(hits.ids()[0], 1);
}

#[wasm_bindgen_test]
fn test_cosine_metric() {
    let store = WasmStore::new(&JsValue::from(2.0), &JsValue::from_str("cosine")).unwrap();
    store.add(&JsValue::from(1u64), &v(&[1.0, 0.0])).unwrap();
    store.add(&JsValue::from(2u64), &v(&[0.0, 1.0])).unwrap();
    let hits = store
        .search(&v(&[0.9, 0.1]), &JsValue::from(1.0), None)
        .unwrap();
    assert_eq!(hits.ids()[0], 1);
}

#[wasm_bindgen_test]
fn test_invalid_metric() {
    let result = WasmStore::new(&JsValue::from(3.0), &JsValue::from_str("invalid"));
    assert!(result.is_err());
}

#[wasm_bindgen_test]
fn test_store_add_batch() {
    let store = WasmStore::new(&JsValue::from(2.0), &JsValue::from_str("l2")).unwrap();
    let ids = [1u64, 2, 3];
    let flat = [0.0f32, 0.0, 1.0, 1.0, 5.0, 5.0];
    store.add_batch(&ids, &v(&flat)).unwrap();
    assert_eq!(store.size().unwrap(), 3);
    let results = store
        .search(&v(&[0.9, 0.9]), &JsValue::from(1.0), None)
        .unwrap();
    assert_eq!(results.ids()[0], 2);

    // duplicate -> Err, all-or-nothing
    assert!(store.add_batch(&[4, 1], &v(&flat[..4])).is_err());
    assert_eq!(store.size().unwrap(), 3);
    assert!(!store.contains(&JsValue::from(4u64)).unwrap());
}

#[wasm_bindgen_test]
fn test_hnsw_add_batch() {
    let index = WasmIndex::new(
        &JsValue::from(2.0),
        &JsValue::from_str("l2"),
        &JsValue::from(100.0),
        &JsValue::from(16.0),
        &JsValue::from(200.0),
        None,
    )
    .unwrap();
    let ids = [10u64, 20];
    let flat = [0.0f32, 0.0, 1.0, 1.0];
    index.add_batch(&ids, &v(&flat)).unwrap();
    assert_eq!(index.size().unwrap(), 2);
    let results = index
        .search(&v(&[0.1, 0.1]), &JsValue::from(1.0), None)
        .unwrap();
    assert_eq!(results.ids()[0], 10);
}

#[wasm_bindgen_test]
fn test_wasm_filtered_search() {
    let store = WasmStore::new(&JsValue::from(2.0), &JsValue::from_str("l2")).unwrap();
    store.add(&JsValue::from(10u64), &v(&[0.0, 0.0])).unwrap();
    store.add(&JsValue::from(20u64), &v(&[1.0, 1.0])).unwrap();

    let opts = js_sys::Object::new();
    let allow_arr = js_sys::Array::new();
    allow_arr.push(&JsValue::from(20));
    js_sys::Reflect::set(&opts, &JsValue::from_str("allow"), &allow_arr).unwrap();

    let res = store
        .search(
            &v(&[0.0, 0.0]),
            &JsValue::from(2.0),
            Some(JsValue::from(opts)),
        )
        .unwrap();
    assert_eq!(res.length(), 1);
    assert_eq!(res.ids()[0], 20);

    let index = WasmIndex::new(
        &JsValue::from(2.0),
        &JsValue::from_str("l2"),
        &JsValue::from(100.0),
        &JsValue::from(16.0),
        &JsValue::from(200.0),
        None,
    )
    .unwrap();
    index.add(&JsValue::from(10u64), &v(&[0.0, 0.0])).unwrap();
    index.add(&JsValue::from(20u64), &v(&[1.0, 1.0])).unwrap();

    let opts2 = js_sys::Object::new();
    let deny_arr = js_sys::Array::new();
    deny_arr.push(&JsValue::from(10));
    js_sys::Reflect::set(&opts2, &JsValue::from_str("deny"), &deny_arr).unwrap();

    let res2 = index
        .search(
            &v(&[0.0, 0.0]),
            &JsValue::from(2.0),
            Some(JsValue::from(opts2)),
        )
        .unwrap();
    assert_eq!(res2.length(), 1);
    assert_eq!(res2.ids()[0], 20);

    // Predicate in options
    let opts_pred = js_sys::Object::new();
    let pred_fn =
        js_sys::Function::new_no_args("return arguments[0] === 10n || arguments[0] === 10;");
    js_sys::Reflect::set(&opts_pred, &JsValue::from_str("predicate"), &pred_fn).unwrap();
    let res_pred = store
        .search(
            &v(&[0.0, 0.0]),
            &JsValue::from(2.0),
            Some(JsValue::from(opts_pred)),
        )
        .unwrap();
    assert_eq!(res_pred.length(), 1);
    assert_eq!(res_pred.ids()[0], 10);

    // Unsorted array must fail validation
    let opts_bad = js_sys::Object::new();
    let bad_arr = js_sys::Array::new();
    bad_arr.push(&JsValue::from(30));
    bad_arr.push(&JsValue::from(10));
    js_sys::Reflect::set(&opts_bad, &JsValue::from_str("allow"), &bad_arr).unwrap();
    assert!(store
        .search(
            &v(&[0.0, 0.0]),
            &JsValue::from(2.0),
            Some(JsValue::from(opts_bad))
        )
        .is_err());
}

fn conflicting_options(allow: bool, deny: bool, predicate: bool) -> JsValue {
    let opts = js_sys::Object::new();
    if allow {
        let ids = js_sys::Array::new();
        ids.push(&JsValue::from(1));
        js_sys::Reflect::set(&opts, &JsValue::from_str("allow"), &ids).unwrap();
    }
    if deny {
        let ids = js_sys::Array::new();
        ids.push(&JsValue::from(2));
        js_sys::Reflect::set(&opts, &JsValue::from_str("deny"), &ids).unwrap();
    }
    if predicate {
        let pred = js_sys::Function::new_no_args("return true;");
        js_sys::Reflect::set(&opts, &JsValue::from_str("predicate"), &pred).unwrap();
    }
    opts.into()
}

#[wasm_bindgen_test]
fn conflicting_filters_carry_err_invalid_parameter() {
    fn code(error: &JsValue) -> Option<String> {
        js_sys::Reflect::get(error, &JsValue::from_str("code"))
            .unwrap()
            .as_string()
    }

    let store = WasmStore::new(&JsValue::from(3.0), &JsValue::from_str("l2")).unwrap();
    store
        .add(&JsValue::from(1u64), &v(&[1.0, 0.0, 0.0]))
        .unwrap();
    let index = WasmIndex::new(
        &JsValue::from(3.0),
        &JsValue::from_str("l2"),
        &JsValue::from(16.0),
        &JsValue::from(4.0),
        &JsValue::from(16.0),
        None,
    )
    .unwrap();
    index
        .add(&JsValue::from(1u64), &v(&[1.0, 0.0, 0.0]))
        .unwrap();

    for (allow, deny, predicate) in [
        (true, true, false),
        (true, false, true),
        (false, true, true),
        (true, true, true),
    ] {
        let options = conflicting_options(allow, deny, predicate);
        let query = v(&[1.0, 0.0, 0.0]);
        let k = JsValue::from(1.0);
        for result in [
            store.search(&query, &k, Some(options.clone())),
            index.search(&query, &k, Some(options)),
        ] {
            match result {
                Err(error) => {
                    assert_eq!(code(&error).as_deref(), Some("ERR_INVALID_PARAMETER"))
                }
                Ok(_) => panic!("conflicting filters must throw"),
            }
        }
    }
}

// --- #39: ids must survive the JS boundary without f32 narrowing ---

const PRECISION_IDS: [u64; 4] = [1 << 24, (1 << 24) + 1, 1 << 53, u64::MAX];

#[wasm_bindgen_test]
fn store_search_round_trips_ids_beyond_f32_precision() {
    let store = WasmStore::new(&JsValue::from(2.0), &JsValue::from_str("l2")).unwrap();
    for (i, id) in PRECISION_IDS.iter().enumerate() {
        store
            .add(&JsValue::from(*id), &v(&[i as f32, 0.0]))
            .unwrap();
    }
    let mut got = store
        .search(&v(&[0.0, 0.0]), &JsValue::from(4.0), None)
        .unwrap()
        .ids();
    got.sort_unstable();
    let mut want = PRECISION_IDS.to_vec();
    want.sort_unstable();
    assert_eq!(got, want);
}

#[wasm_bindgen_test]
fn hnsw_search_round_trips_ids_beyond_f32_precision() {
    let index = WasmIndex::new(
        &JsValue::from(2.0),
        &JsValue::from_str("l2"),
        &JsValue::from(16.0),
        &JsValue::from(16.0),
        &JsValue::from(100.0),
        None,
    )
    .unwrap();
    for (i, id) in PRECISION_IDS.iter().enumerate() {
        index
            .add(&JsValue::from(*id), &v(&[i as f32, 0.0]))
            .unwrap();
    }
    let mut got = index
        .search(&v(&[0.0, 0.0]), &JsValue::from(4.0), None)
        .unwrap()
        .ids();
    got.sort_unstable();
    let mut want = PRECISION_IDS.to_vec();
    want.sort_unstable();
    assert_eq!(got, want);
}

#[wasm_bindgen_test]
fn test_non_finite_vectors_and_queries_are_rejected() {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let store = WasmStore::new(&JsValue::from(2.0), &JsValue::from_str("l2")).unwrap();
        assert!(store.add(&JsValue::from(1u64), &v(&[value, 0.0])).is_err());
        assert_eq!(store.size().unwrap(), 0);
        store.add(&JsValue::from(2u64), &v(&[0.0, 0.0])).unwrap();
        assert!(store
            .search(&v(&[value, 0.0]), &JsValue::from(1.0), None)
            .is_err());

        let index = WasmIndex::new(
            &JsValue::from(2.0),
            &JsValue::from_str("l2"),
            &JsValue::from(4.0),
            &JsValue::from(2.0),
            &JsValue::from(10.0),
            None,
        )
        .unwrap();
        assert!(index.add(&JsValue::from(1u64), &v(&[value, 0.0])).is_err());
        assert_eq!(index.size().unwrap(), 0);
    }
}

#[wasm_bindgen_test]
fn every_metric_round_trips_and_is_reportable() {
    // Dot had no coverage here, and neither class could report the metric it
    // was built with. The reported spelling is the one the constructor takes,
    // so it can be fed straight back.
    for name in ["l2", "cosine", "dot"] {
        let store = WasmStore::new(&JsValue::from(2.0), &JsValue::from_str(name)).unwrap();
        assert_eq!(store.metric(), name);
        let index = WasmIndex::new(
            &JsValue::from(2.0),
            &JsValue::from_str(name),
            &JsValue::from(16.0),
            &JsValue::from(4.0),
            &JsValue::from(40.0),
            None,
        )
        .unwrap();
        assert_eq!(index.metric(), name);
        // Round-trips through the constructor it names.
        assert!(WasmStore::new(&JsValue::from(2.0), &JsValue::from_str(&store.metric())).is_ok());
    }
}

#[wasm_bindgen_test]
fn dot_ranks_by_largest_inner_product() {
    let store = WasmStore::new(&JsValue::from(2.0), &JsValue::from_str("dot")).unwrap();
    store.add(&JsValue::from(1u64), &v(&[1.0, 0.0])).unwrap();
    store.add(&JsValue::from(2u64), &v(&[4.0, 0.0])).unwrap();
    store.add(&JsValue::from(3u64), &v(&[0.0, 1.0])).unwrap();
    let hits = store
        .search(&v(&[1.0, 0.0]), &JsValue::from(3.0), None)
        .unwrap();
    let ids = hits.ids();
    assert_eq!(ids[0], 2, "dot must rank the largest inner product first");
    assert_eq!(ids[2], 3);
}

/// `remove` shipped without `tombstones` or `compact`, so a browser app that
/// churns entries — the workload an embedded vector DB exists for — grew
/// without bound in the most memory-constrained runtime this project targets,
/// with no API to measure or reclaim it.
#[wasm_bindgen_test]
fn a_deleted_entry_can_be_measured_and_reclaimed() {
    let index = WasmIndex::new(
        &JsValue::from(1.0),
        &JsValue::from_str("l2"),
        &JsValue::from(16.0),
        &JsValue::from(4.0),
        &JsValue::from(16.0),
        None,
    )
    .unwrap();
    for id in 0..8u64 {
        index.add(&JsValue::from(id), &v(&[id as f32])).unwrap();
    }
    assert_eq!(index.tombstones().unwrap(), 0);

    index.remove(&JsValue::from(3u64)).unwrap();
    index.remove(&JsValue::from(5u64)).unwrap();
    assert_eq!(index.size().unwrap(), 6);
    assert_eq!(
        index.tombstones().unwrap(),
        2,
        "a deletion must be observable"
    );

    index.compact().unwrap();
    assert_eq!(
        index.tombstones().unwrap(),
        0,
        "compaction must reclaim the slots"
    );
    assert_eq!(
        index.size().unwrap(),
        6,
        "compaction must keep the live set"
    );
    for id in [0u64, 1, 2, 4, 6, 7] {
        assert!(index.contains(&JsValue::from(id)).unwrap(), "{id} was live");
    }
    assert!(!index.contains(&JsValue::from(3u64)).unwrap());
}

/// A JS caller could not read a stored vector back from `ApproxIndex` at all —
/// `FlatIndex` had `get`, this had neither spelling — while the README claimed
/// wasm supports "lookup methods".
#[wasm_bindgen_test]
fn a_stored_vector_can_be_read_back() {
    let index = WasmIndex::new(
        &JsValue::from(3.0),
        &JsValue::from_str("l2"),
        &JsValue::from(16.0),
        &JsValue::from(4.0),
        &JsValue::from(16.0),
        None,
    )
    .unwrap();
    index
        .add(&JsValue::from(7u64), &v(&[1.0, 2.0, 3.0]))
        .unwrap();
    assert_eq!(
        index.get_vector(&JsValue::from(7u64)).unwrap(),
        Some(vec![1.0, 2.0, 3.0])
    );
    assert_eq!(
        index.get(&JsValue::from(7u64)).unwrap(),
        Some(vec![1.0, 2.0, 3.0])
    );
    assert_eq!(index.get_vector(&JsValue::from(99u64)).unwrap(), None);
}

/// Both read spellings exist on both index types (#85). `ApproxIndex` had the
/// pair and `FlatIndex` only `get`, so a program written against the graph
/// index broke on the one swap the pair exists to make painless.
#[wasm_bindgen_test]
fn both_read_spellings_exist_on_the_exact_index_too() {
    let store = WasmStore::new(&JsValue::from(3.0), &JsValue::from_str("l2")).unwrap();
    store
        .add(&JsValue::from(7u64), &v(&[1.0, 2.0, 3.0]))
        .unwrap();
    assert_eq!(
        store.get(&JsValue::from(7u64)).unwrap(),
        Some(vec![1.0, 2.0, 3.0])
    );
    assert_eq!(
        store.get_vector(&JsValue::from(7u64)).unwrap(),
        Some(vec![1.0, 2.0, 3.0])
    );
    assert_eq!(store.get_vector(&JsValue::from(99u64)).unwrap(), None);
}

/// The seed was hardcoded to 42, so reproducible graph construction was
/// impossible from JS. Omitting it must keep the previous default.
#[wasm_bindgen_test]
fn the_construction_seed_is_settable_and_defaults_as_before() {
    let defaulted = WasmIndex::new(
        &JsValue::from(2.0),
        &JsValue::from_str("l2"),
        &JsValue::from(16.0),
        &JsValue::from(4.0),
        &JsValue::from(16.0),
        None,
    )
    .unwrap();
    assert_eq!(defaulted.seed(), 42);

    let seeded = WasmIndex::new(
        &JsValue::from(2.0),
        &JsValue::from_str("l2"),
        &JsValue::from(16.0),
        &JsValue::from(4.0),
        &JsValue::from(16.0),
        Some(JsValue::from(1234.0)),
    )
    .unwrap();
    assert_eq!(seeded.seed(), 1234);
    assert_eq!(seeded.m(), 4);
    assert_eq!(seeded.ef_construction(), 16);
    assert_eq!(seeded.capacity().unwrap(), 16);
}

/// Every other mutator takes `&self`; `remove` alone took `&mut self`, which in
/// wasm-bindgen means a JS caller holding any other borrow of the object gets
/// "recursive use of an object detected" instead of a deletion.
#[wasm_bindgen_test]
fn remove_does_not_require_an_exclusive_borrow() {
    let index = WasmIndex::new(
        &JsValue::from(1.0),
        &JsValue::from_str("l2"),
        &JsValue::from(16.0),
        &JsValue::from(4.0),
        &JsValue::from(16.0),
        None,
    )
    .unwrap();
    index.add(&JsValue::from(1u64), &v(&[1.0])).unwrap();
    let shared = &index;
    shared.remove(&JsValue::from(1u64)).unwrap();
    assert_eq!(shared.size().unwrap(), 0);
}

/// A non-string `metric` used to trap inside wasm-bindgen's string marshalling
/// with `RuntimeError: memory access out of bounds`, an opaque VM fault where
/// every other bad constructor argument throws a descriptive error. Nothing
/// covered it: the suite passed on the trapping build, because every test
/// passes a string. Reverting the check would leave it green.
#[wasm_bindgen_test]
fn a_non_string_metric_is_rejected_not_trapped() {
    for value in [
        JsValue::from_f64(5.0),
        JsValue::from_bool(true),
        JsValue::NULL,
        JsValue::UNDEFINED,
        JsValue::from(js_sys::Array::new()),
        JsValue::from(js_sys::Object::new()),
    ] {
        let store = WasmStore::new(&JsValue::from(2.0), &value);
        assert!(store.is_err(), "{value:?} was accepted as a metric");
        let index = WasmIndex::new(
            &JsValue::from(2.0),
            &value,
            &JsValue::from(16.0),
            &JsValue::from(4.0),
            &JsValue::from(40.0),
            None,
        );
        assert!(index.is_err(), "{value:?} was accepted as a metric");
    }
    // A string that is not a metric stays a metric error, not a type error.
    assert!(WasmStore::new(&JsValue::from(2.0), &JsValue::from_str("nope")).is_err());
}

/// `upsert` is one locked operation where `remove` then `add` is two.
///
/// wasm shipped without it while Rust, Python and the C ABI had it, and the
/// README stated the omission without a reason. There is none: persistence is
/// absent because a browser has no filesystem, but this is pure in-memory
/// state, and `add` and `remove` were already exposed.
#[wasm_bindgen_test]
fn upsert_replaces_in_place_and_inserts_when_absent() {
    let index = WasmIndex::new(
        &JsValue::from(3.0),
        &JsValue::from_str("l2"),
        &JsValue::from(100.0),
        &JsValue::from(16.0),
        &JsValue::from(200.0),
        None,
    )
    .unwrap();
    index
        .add(&JsValue::from(1u64), &v(&[0.0, 0.0, 0.0]))
        .unwrap();

    index
        .upsert(&JsValue::from(1u64), &v(&[5.0, 5.0, 5.0]))
        .unwrap();
    assert_eq!(
        index.size().unwrap(),
        1,
        "replacing must not grow the index"
    );
    assert_eq!(
        index.get(&JsValue::from(1u64)).unwrap(),
        Some(vec![5.0, 5.0, 5.0])
    );
    assert_eq!(
        index.tombstones().unwrap(),
        1,
        "the replaced slot is tombstoned"
    );

    index
        .upsert(&JsValue::from(2u64), &v(&[1.0, 1.0, 1.0]))
        .unwrap();
    assert_eq!(
        index.size().unwrap(),
        2,
        "an absent id is inserted, not refused"
    );

    // The property that makes this worth having over remove-then-add: a
    // rejected upsert leaves the entry alone, where the two-call form can
    // fail after the removal and lose it.
    assert!(index.upsert(&JsValue::from(1u64), &v(&[1.0, 1.0])).is_err());
    assert!(
        index.contains(&JsValue::from(1u64)).unwrap(),
        "a failed upsert must not delete"
    );
    assert_eq!(
        index.get(&JsValue::from(1u64)).unwrap(),
        Some(vec![5.0, 5.0, 5.0])
    );
}

/// A beam width for one query, leaving the index's own setting alone.
///
/// The fixture matters more than the assertions. An earlier version used 60
/// collinear points, where even the narrowest legal beam returns the exact
/// answer -- so widened and un-widened searches gave identical ids and the
/// test passed with the parameter wired to nothing. A review proved it by
/// replacing `search_with` with `search`: all 22 tests stayed green. Recall
/// has to actually differ for this to detect anything.
#[wasm_bindgen_test]
fn per_query_ef_search_widens_the_search_and_leaves_the_setting_alone() {
    const N: usize = 2000;
    const DIM: usize = 32;
    const K: usize = 10;

    // A deterministic LCG: a fixed fixture without pulling in a dependency.
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / (1u32 << 31) as f32) - 0.5
    };
    let vectors: Vec<f32> = (0..N * DIM).map(|_| next()).collect();

    // A sparse graph (m=4, ef_construction=8) over random high-dimensional
    // vectors is where a narrow beam genuinely misses: the adversarial case
    // for a proximity graph, which is the point.
    let index = WasmIndex::new(
        &JsValue::from(DIM as f64),
        &JsValue::from_str("l2"),
        &JsValue::from(N as f64),
        &JsValue::from(4.0),
        &JsValue::from(8.0),
        Some(JsValue::from(7.0)),
    )
    .unwrap();
    let ids: Vec<u64> = (0..N as u64).collect();
    index.add_batch(&ids, &v(&vectors)).unwrap();
    index.set_ef_search(&JsValue::from(1.0)).unwrap();

    let query = &vectors[..DIM];
    let mut exact: Vec<(u64, f32)> = (0..N)
        .map(|i| {
            let v = &vectors[i * DIM..(i + 1) * DIM];
            let d: f32 = query.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum();
            (i as u64, d)
        })
        .collect();
    exact.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(a.0.cmp(&b.0)));
    let truth: Vec<u64> = exact[..K].iter().map(|(id, _)| *id).collect();
    let found = |hits: Vec<u64>| hits.iter().filter(|id| truth.contains(id)).count();

    let narrow = found(
        index
            .search(&v(query), &JsValue::from(K as f64), None)
            .unwrap()
            .ids(),
    );
    let widened = found(
        index
            .search(
                &v(query),
                &JsValue::from(K as f64),
                Some(JsValue::from(400.0)),
            )
            .unwrap()
            .ids(),
    );
    assert!(
        widened > narrow,
        "a wider beam must find more true neighbours: narrow {narrow}/{K}, widened \
         {widened}/{K} — equal means the argument never reached search_with"
    );
    assert_eq!(
        index.ef_search(),
        1,
        "a per-query width must not write to the shared property"
    );

    // Omitting it falls back to that property, and it is validated like `k`.
    assert_eq!(
        index
            .search(&v(query), &JsValue::from(5.0), None)
            .unwrap()
            .length(),
        5
    );
    assert!(index
        .search(&v(query), &JsValue::from(5.0), Some(JsValue::from(-1.0)))
        .is_err());
    assert!(index
        .search(
            &v(query),
            &JsValue::from(5.0),
            Some(JsValue::from(f64::NAN))
        )
        .is_err());
    // 0 is the narrowest legal override, raised to `k` — not a fallback.
    assert_eq!(
        index
            .search(&v(query), &JsValue::from(5.0), Some(JsValue::from(0.0)))
            .unwrap()
            .length(),
        5
    );
}

/// Persistence is the reason a browser application does not rebuild on every
/// load. The bytes are a VNDB file, so they load in Rust, Python and C.
#[wasm_bindgen_test]
fn to_bytes_round_trips_through_from_bytes() {
    let index = WasmIndex::new(
        &JsValue::from(2.0),
        &JsValue::from_str("l2"),
        &JsValue::from(16.0),
        &JsValue::from(4.0),
        &JsValue::from(16.0),
        Some(JsValue::from(7.0)),
    )
    .unwrap();
    index.add(&JsValue::from(101u64), &v(&[1.0, 0.0])).unwrap();
    index.add(&JsValue::from(202u64), &v(&[0.0, 1.0])).unwrap();
    index.set_ef_search(&JsValue::from(32.0)).unwrap();

    let bytes = index.to_bytes().unwrap();
    assert!(bytes.starts_with(b"VNDB"), "wasm save must be a VNDB file");
    let loaded = WasmIndex::from_bytes(&bytes).unwrap();
    assert_eq!(loaded.size().unwrap(), 2);
    assert_eq!(loaded.dimension(), 2);
    assert_eq!(loaded.metric(), "l2");
    assert_eq!(loaded.ef_search(), 32);
    assert_eq!(
        loaded.get(&JsValue::from(101u64)).unwrap(),
        Some(vec![1.0, 0.0])
    );
    assert_eq!(
        loaded
            .search(&v(&[1.0, 0.0]), &JsValue::from(1.0), None)
            .unwrap()
            .ids()[0],
        101
    );
    assert_eq!(loaded.to_bytes().unwrap(), bytes);
}

/// The vocabulary settled by RFC 0011, as the WebAssembly column of
/// `conformance/vocabulary/README.md`: a lookup miss is `undefined` (`None`
/// here, which wasm-bindgen marshals to `undefined`), the count is `size()`,
/// emptiness is `size() === 0`, `contains` stays the cheaper probe, `remove`
/// of a missing id stays an error, and the beam default is the `efSearch`
/// property — the JS spelling is asserted against the generated declarations
/// in `tests/node.cjs`.
#[wasm_bindgen_test]
fn the_vocabulary_of_rfc_0011() {
    let store = WasmStore::new(&JsValue::from(2.0), &JsValue::from_str("l2")).unwrap();
    let index = WasmIndex::new(
        &JsValue::from(2.0),
        &JsValue::from_str("l2"),
        &JsValue::from(16.0),
        &JsValue::from(4.0),
        &JsValue::from(16.0),
        None,
    )
    .unwrap();
    assert_eq!(store.size().unwrap(), 0);
    assert_eq!(index.size().unwrap(), 0);
    assert_eq!(store.get(&JsValue::from(7u64)).unwrap(), None);
    assert_eq!(store.get_vector(&JsValue::from(7u64)).unwrap(), None);
    assert_eq!(index.get(&JsValue::from(7u64)).unwrap(), None);
    assert_eq!(index.get_vector(&JsValue::from(7u64)).unwrap(), None);
    assert!(!store.contains(&JsValue::from(7u64)).unwrap());
    assert!(!index.contains(&JsValue::from(7u64)).unwrap());
    assert!(
        store.remove(&JsValue::from(7u64)).is_err(),
        "remove is not named get"
    );
    assert!(
        index.remove(&JsValue::from(7u64)).is_err(),
        "remove is not named get"
    );

    store.add(&JsValue::from(7u64), &v(&[1.0, 0.0])).unwrap();
    index.add(&JsValue::from(7u64), &v(&[1.0, 0.0])).unwrap();
    assert_eq!(
        store.get(&JsValue::from(7u64)).unwrap(),
        Some(vec![1.0, 0.0])
    );
    assert_eq!(
        index.get_vector(&JsValue::from(7u64)).unwrap(),
        Some(vec![1.0, 0.0])
    );
    assert_eq!(store.size().unwrap(), 1);
    assert_eq!(index.size().unwrap(), 1);

    assert_eq!(index.ef_search(), 50, "documented default");
    index.set_ef_search(&JsValue::from(64.0)).unwrap();
    assert_eq!(index.ef_search(), 64);
    assert!(index.set_ef_search(&JsValue::from(-1.0)).is_err());
    assert_eq!(index.ef_search(), 64, "a rejected value leaves the setting");
}

#[wasm_bindgen_test]
fn from_bytes_rejects_corrupt_input() {
    assert!(WasmIndex::from_bytes(b"not a vanedb file").is_err());
    assert!(WasmIndex::from_bytes(&[]).is_err());
}

// --- Re-entrancy: a predicate calling back into the index it filters ---
//
// The predicate runs under the index's read lock. In a single-threaded wasm
// module nothing could ever release it, so the page hung. Every such call now
// throws an Error carrying a `code` the caller can branch on.

#[wasm_bindgen_test]
fn predicate_calling_back_into_the_same_index_throws_instead_of_hanging() {
    use std::cell::RefCell;
    use std::rc::Rc;
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen::JsCast;

    fn assert_reentrant(error: &JsValue) {
        assert!(error.is_instance_of::<js_sys::Error>());
        let code = js_sys::Reflect::get(error, &JsValue::from_str("code")).unwrap();
        assert_eq!(code.as_string().as_deref(), Some(REENTRANT_SEARCH_CODE));
        let message = js_sys::Reflect::get(error, &JsValue::from_str("message")).unwrap();
        assert!(message
            .as_string()
            .unwrap()
            .contains("must not call methods on the index being searched"));
    }

    fn options_with(predicate: &Closure<dyn Fn(JsValue) -> bool>) -> JsValue {
        let opts = js_sys::Object::new();
        js_sys::Reflect::set(&opts, &JsValue::from_str("predicate"), predicate.as_ref()).unwrap();
        opts.into()
    }

    // ApproxIndex: writes, reads and nested searches all throw.
    let index = Rc::new(
        WasmIndex::new(
            &JsValue::from(1.0),
            &JsValue::from_str("l2"),
            &JsValue::from(8.0),
            &JsValue::from(4.0),
            &JsValue::from(16.0),
            None,
        )
        .unwrap(),
    );
    index.add(&JsValue::from(1u64), &v(&[0.0])).unwrap();
    let errors: Rc<RefCell<Vec<JsValue>>> = Rc::new(RefCell::new(Vec::new()));
    let predicate = {
        let index = Rc::clone(&index);
        let errors = Rc::clone(&errors);
        Closure::<dyn Fn(JsValue) -> bool>::new(move |_id: JsValue| {
            let mut errors = errors.borrow_mut();
            errors.push(index.add(&JsValue::from(2u64), &v(&[1.0])).unwrap_err());
            errors.push(index.size().unwrap_err());
            errors.push(
                index
                    .search(&v(&[0.0]), &JsValue::from(1.0), None)
                    .err()
                    .expect("nested search must throw"),
            );
            true
        })
    };
    let hits = index
        .search(
            &v(&[0.0]),
            &JsValue::from(1.0),
            Some(options_with(&predicate)),
        )
        .unwrap();
    assert_eq!(hits.ids(), vec![1], "the outer search still completes");
    assert_eq!(errors.borrow().len(), 3);
    for error in errors.borrow().iter() {
        assert_reentrant(error);
    }
    // The guard is released with the search.
    index.add(&JsValue::from(2u64), &v(&[1.0])).unwrap();
    assert_eq!(index.size().unwrap(), 2);

    // FlatIndex: the same contract.
    let store = Rc::new(WasmStore::new(&JsValue::from(1.0), &JsValue::from_str("l2")).unwrap());
    store.add(&JsValue::from(1u64), &v(&[0.0])).unwrap();
    let store_errors: Rc<RefCell<Vec<JsValue>>> = Rc::new(RefCell::new(Vec::new()));
    let predicate = {
        let store = Rc::clone(&store);
        let errors = Rc::clone(&store_errors);
        Closure::<dyn Fn(JsValue) -> bool>::new(move |_id: JsValue| {
            errors
                .borrow_mut()
                .push(store.remove(&JsValue::from(1u64)).unwrap_err());
            true
        })
    };
    let hits = store
        .search(
            &v(&[0.0]),
            &JsValue::from(1.0),
            Some(options_with(&predicate)),
        )
        .unwrap();
    assert_eq!(hits.ids(), vec![1]);
    assert_eq!(store_errors.borrow().len(), 1);
    assert_reentrant(&store_errors.borrow()[0]);
    store.remove(&JsValue::from(1u64)).unwrap();
    assert_eq!(store.size().unwrap(), 0);

    // A different index remains usable from the predicate.
    let other = Rc::new(
        WasmIndex::new(
            &JsValue::from(1.0),
            &JsValue::from_str("l2"),
            &JsValue::from(8.0),
            &JsValue::from(4.0),
            &JsValue::from(16.0),
            None,
        )
        .unwrap(),
    );
    other.add(&JsValue::from(7u64), &v(&[0.0])).unwrap();
    let predicate = {
        let other = Rc::clone(&other);
        Closure::<dyn Fn(JsValue) -> bool>::new(move |_id: JsValue| {
            other.contains(&JsValue::from(7u64)).unwrap()
        })
    };
    let hits = index
        .search(
            &v(&[0.0]),
            &JsValue::from(2.0),
            Some(options_with(&predicate)),
        )
        .unwrap();
    assert_eq!(hits.length(), 2);
}

#[wasm_bindgen_test]
fn filtered_search_retries_up_to_default_and_explicit_beam_caps() {
    use std::cell::Cell;
    use std::rc::Rc;
    use wasm_bindgen::closure::Closure;

    const N: usize = 2000;
    const DIM: usize = 16;
    let mut state = 42u64;
    let vectors: Vec<f32> = (0..N * DIM)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 40) as f32 / (1u32 << 24) as f32
        })
        .collect();
    let index = WasmIndex::new(
        &JsValue::from(DIM as f64),
        &JsValue::from_str("l2"),
        &JsValue::from(N as f64),
        &JsValue::from(16.0),
        &JsValue::from(200.0),
        Some(JsValue::from(42.0)),
    )
    .unwrap();
    index
        .add_batch(&(0..N as u64).collect::<Vec<_>>(), &v(&vectors))
        .unwrap();
    let calls = Rc::new(Cell::new(0usize));
    let counter = Rc::clone(&calls);
    let reject = Closure::<dyn Fn(JsValue) -> bool>::new(move |_| {
        counter.set(counter.get() + 1);
        false
    });
    let run = |cap: Option<f64>| {
        calls.set(0);
        let options = js_sys::Object::new();
        js_sys::Reflect::set(&options, &"predicate".into(), reject.as_ref()).unwrap();
        js_sys::Reflect::set(&options, &"efSearch".into(), &10.0.into()).unwrap();
        if let Some(cap) = cap {
            js_sys::Reflect::set(&options, &"maxEfSearch".into(), &cap.into()).unwrap();
        }
        assert_eq!(
            index
                .search(
                    &v(&vectors[..DIM]),
                    &JsValue::from(10.0),
                    Some(options.into())
                )
                .unwrap()
                .length(),
            0
        );
        calls.get()
    };
    let single = run(Some(10.0));
    assert!(
        single > 40,
        "first-pass visits must exceed the beam ceiling"
    );
    let explicit = run(Some(40.0));
    assert!(explicit > single, "explicit cap must permit retries");
    assert_eq!(
        run(None),
        explicit,
        "default cap is four times the initial beam"
    );
}

fn splitmix_unit(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

#[wasm_bindgen_test]
fn filtered_search_reports_beam_capped_on_the_pinned_l2_fixture() {
    const N: usize = 20_000;
    const DIM: usize = 32;
    const K: usize = 10;
    let mut state = 42u64;
    let vectors: Vec<f32> = (0..N * DIM).map(|_| splitmix_unit(&mut state)).collect();
    let index = WasmIndex::new(
        &JsValue::from(DIM as f64),
        &JsValue::from_str("l2"),
        &JsValue::from(N as f64),
        &JsValue::from(16.0),
        &JsValue::from(200.0),
        Some(JsValue::from(42.0)),
    )
    .unwrap();
    index
        .add_batch(&(0..N as u64).collect::<Vec<_>>(), &v(&vectors))
        .unwrap();
    let allowed: Vec<u64> = (0..N as u64).step_by(500).collect();
    let small: Vec<u64> = allowed.iter().copied().take(5).collect();
    let options = |ids: &[u64], ef: Option<f64>| {
        let opts = js_sys::Object::new();
        let allow = js_sys::Array::new();
        for &id in ids {
            allow.push(&JsValue::from(id));
        }
        js_sys::Reflect::set(&opts, &"allow".into(), &allow).unwrap();
        if let Some(ef) = ef {
            js_sys::Reflect::set(&opts, &"efSearch".into(), &ef.into()).unwrap();
        }
        JsValue::from(opts)
    };
    let mut query_state = 0xC0FF_EE00_D15E_A5E5u64;
    let mut wide_short = 0usize;
    for _ in 0..200 {
        let query: Vec<f32> = (0..DIM).map(|_| splitmix_unit(&mut query_state)).collect();
        let found = index
            .search(
                &v(&query),
                &JsValue::from(K as f64),
                Some(options(&allowed, None)),
            )
            .unwrap();
        if found.length() < K {
            assert!(found.beam_capped());
        } else {
            assert!(!found.beam_capped());
        }
        let few = index
            .search(
                &v(&query),
                &JsValue::from(K as f64),
                Some(options(&small, None)),
            )
            .unwrap();
        assert!(few.length() < K);
        assert!(!few.beam_capped());
        let filled = index
            .search(
                &v(&query),
                &JsValue::from(K as f64),
                Some(options(&allowed, Some(500.0))),
            )
            .unwrap();
        if filled.length() < K {
            wide_short += 1;
        }
        if filled.length() == K {
            assert!(!filled.beam_capped());
        }
    }
    assert_eq!(wide_short, 0);
}

/// Every engine failure throws an `Error` whose `code` mirrors the C ABI's
/// status name (#262), so a caller can branch without matching the message.
#[wasm_bindgen_test]
fn engine_failures_carry_a_code() {
    fn code(error: JsValue) -> String {
        js_sys::Reflect::get(&error, &JsValue::from_str("code"))
            .unwrap()
            .as_string()
            .expect("an engine failure carries a string code")
    }
    let store = WasmStore::new(&JsValue::from(2.0), &JsValue::from_str("l2")).unwrap();
    store.add(&JsValue::from(1u64), &v(&[1.0, 2.0])).unwrap();
    assert_eq!(
        code(store.add(&JsValue::from(2u64), &v(&[1.0])).err().unwrap()),
        "ERR_DIMENSION_MISMATCH"
    );
    assert_eq!(
        code(
            store
                .add(&JsValue::from(1u64), &v(&[1.0, 2.0]))
                .err()
                .unwrap()
        ),
        "ERR_DUPLICATE_ID"
    );
    assert_eq!(
        code(store.remove(&JsValue::from(9u64)).err().unwrap()),
        "ERR_NOT_FOUND"
    );
    assert_eq!(
        code(
            store
                .search(&v(&[1.0, 2.0]), &JsValue::from(0.0), None)
                .err()
                .unwrap()
        ),
        "ERR_INVALID_K"
    );
    assert_eq!(
        code(
            store
                .add(&JsValue::from(3u64), &v(&[f32::NAN, 0.0]))
                .err()
                .unwrap()
        ),
        "ERR_NON_FINITE_VALUE"
    );
    assert_eq!(
        code(
            WasmStore::new(&JsValue::from(0.0), &JsValue::from_str("l2"))
                .err()
                .unwrap()
        ),
        "ERR_ZERO_DIMENSION"
    );
    assert_eq!(
        code(WasmIndex::from_bytes(b"not a graph").err().unwrap()),
        "ERR_CORRUPT"
    );
    let message = js_sys::Reflect::get(
        &store.remove(&JsValue::from(9u64)).err().unwrap(),
        &JsValue::from_str("message"),
    )
    .unwrap();
    assert_eq!(
        message.as_string().as_deref(),
        Some("vector not found: 9"),
        "the message is still the engine's own text"
    );
    // An argument the binding rejects before the engine sees it carries no
    // code: that boundary is a separate decision on #262.
    let boundary = store
        .add(&JsValue::from(-1.0), &v(&[1.0, 2.0]))
        .err()
        .unwrap();
    assert!(js_sys::Reflect::get(&boundary, &JsValue::from_str("code"))
        .unwrap()
        .is_undefined());
}

fn cosine_flat() -> WasmStore {
    let index = WasmStore::new(&JsValue::from(3.0), &JsValue::from_str("cosine")).unwrap();
    index
        .add(&JsValue::from(101u64), &v(&[1.0, 0.0, 0.0]))
        .unwrap();
    index
        .add(&JsValue::from(202u64), &v(&[0.0, 1.0, 0.0]))
        .unwrap();
    index
}

fn cosine_approx() -> WasmIndex {
    let index = WasmIndex::new(
        &JsValue::from(3.0),
        &JsValue::from_str("cosine"),
        &JsValue::from(16.0),
        &JsValue::from(8.0),
        &JsValue::from(32.0),
        None,
    )
    .unwrap();
    index
        .add(&JsValue::from(101u64), &v(&[1.0, 0.0, 0.0]))
        .unwrap();
    index
        .add(&JsValue::from(202u64), &v(&[0.0, 1.0, 0.0]))
        .unwrap();
    index
}

fn predicate_options(expression: &str) -> JsValue {
    let factory = js_sys::Function::new_no_args(&format!(
        "globalThis.__vanedbPredicateCalls = 0; \
         const inner = ({expression}); \
         return (id) => {{ globalThis.__vanedbPredicateCalls++; return inner(id); }};"
    ));
    let predicate = factory.call0(&JsValue::NULL).unwrap();
    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &JsValue::from_str("predicate"), &predicate).unwrap();
    options.into()
}

fn predicate_calls() -> f64 {
    js_sys::Reflect::get(
        &js_sys::global(),
        &JsValue::from_str("__vanedbPredicateCalls"),
    )
    .unwrap()
    .as_f64()
    .unwrap()
}

fn search_flat(index: &WasmStore, expression: &str) -> Result<WasmSearchResults, JsValue> {
    index.search(
        &v(&[1.0, 0.0, 0.0]),
        &JsValue::from(2.0),
        Some(predicate_options(expression)),
    )
}

fn search_approx(index: &WasmIndex, expression: &str) -> Result<WasmSearchResults, JsValue> {
    index.search(
        &v(&[1.0, 0.0, 0.0]),
        &JsValue::from(2.0),
        Some(predicate_options(expression)),
    )
}

fn assert_type_error(err: &JsValue) {
    use wasm_bindgen::JsCast;
    assert!(err.is_instance_of::<js_sys::TypeError>());
    let message = js_sys::Reflect::get(err, &JsValue::from_str("message"))
        .unwrap()
        .as_string()
        .unwrap();
    assert!(
        message.contains("synchronous verdict"),
        "unexpected error: {message}"
    );
    assert!(js_sys::Reflect::get(err, &JsValue::from_str("code"))
        .unwrap()
        .is_undefined());
}

#[wasm_bindgen_test]
fn deferred_predicate_results_throw_type_error() {
    const DEFERRED: &[&str] = &[
        "async () => false",
        "() => Promise.resolve(false)",
        "() => ({ then(resolve) { resolve(false); } })",
        "() => Object.assign(() => {}, { then(resolve) { resolve(false); } })",
        "function* () { return false; }",
        "async function* () { return false; }",
        "async () => { throw new Error('metadata'); }",
    ];
    for expression in DEFERRED {
        let flat = cosine_flat();
        match search_flat(&flat, expression) {
            Err(err) => assert_type_error(&err),
            Ok(hits) => panic!("{expression} kept {} flat ids", hits.length()),
        }
        assert_eq!(predicate_calls(), 1.0, "{expression}");
        assert_eq!(
            flat.search(&v(&[1.0, 0.0, 0.0]), &JsValue::from(2.0), None)
                .unwrap()
                .ids(),
            vec![101, 202]
        );

        let approx = cosine_approx();
        match search_approx(&approx, expression) {
            Err(err) => assert_type_error(&err),
            Ok(hits) => panic!("{expression} kept {} approx ids", hits.length()),
        }
        assert_eq!(predicate_calls(), 1.0, "{expression}");
        assert_eq!(
            approx
                .search(&v(&[1.0, 0.0, 0.0]), &JsValue::from(2.0), None)
                .unwrap()
                .ids(),
            vec![101, 202]
        );
    }
}

#[wasm_bindgen_test]
fn synchronous_predicate_truthiness_still_filters() {
    let cases = [
        ("() => false", Vec::<u64>::new()),
        ("() => true", vec![101, 202]),
        ("() => 0", Vec::new()),
        ("() => 1", vec![101, 202]),
        ("() => null", Vec::new()),
        ("() => undefined", Vec::new()),
        ("() => ({})", vec![101, 202]),
        ("() => []", vec![101, 202]),
        ("() => ({ then: 1 })", vec![101, 202]),
        ("() => (() => false)", vec![101, 202]),
    ];
    for (expression, expected) in cases {
        let flat = cosine_flat();
        assert_eq!(
            search_flat(&flat, expression).unwrap().ids(),
            expected,
            "flat {expression}"
        );
        let approx = cosine_approx();
        assert_eq!(
            search_approx(&approx, expression).unwrap().ids(),
            expected,
            "approx {expression}"
        );
    }
}
