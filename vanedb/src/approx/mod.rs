//! Approximate nearest-neighbour search over an HNSW graph.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::RwLock;
use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::distance::{distance_fn, DistanceFn, Metric};
use crate::error::{Result, VaneError};
use crate::flat::SearchResult;
use crate::id_hash::{IdMap, IdSet};
use crate::validation::{compare_distances, validate_finite, validate_query, validate_vector};
use storage::ChunkedVectors;

/// Upper bound on how many sibling-array slots a capacity hint pre-reserves.
/// The vectors themselves grow chunk by chunk; these arrays are small per
/// entry, but a hint of 10^9 should still not allocate gigabytes up front.
const RESERVE_CAP: usize = 1 << 20;

/// Largest number of vectors this engine will accept, from a builder hint or
/// from a file. Mirrors `MAX_VEC_SIZE` in vanedb-cpp `cpp/src/core/approx_index.h`.
///
/// Storage grows on demand, so this is not an allocation bound. It rejects
/// values that can only be a mistake -- a capacity of `usize::MAX / 4096` is
/// a bug in the caller, not a plan.
pub(super) const MAX_ELEMENTS: usize = 100_000_000;

fn check_slot_growth(stored: usize, additional: usize) -> Result<()> {
    if stored
        .checked_add(additional)
        .is_none_or(|total| total > MAX_ELEMENTS)
    {
        return Err(VaneError::InvalidParameter(
            "stored slots exceed the 100 million persistence limit; compact deleted slots first",
        ));
    }
    Ok(())
}

pub mod filter;
mod graph_format;
mod persistence;
mod spanning;
mod storage;

pub use filter::Filter;

/// Hits from an [`ApproxIndex`] search, plus whether a filtered beam stopped
/// before it found every match it had room for.
///
/// A result that holds every live id the filter matches reports
/// [`beam_capped`](Self::beam_capped) as `false` however short it is, and so
/// do unfiltered searches and exact scans. The flag lives here rather than on
/// [`SearchResult`] so the per-hit layout stays unchanged.
#[derive(Debug, Clone)]
pub struct FilteredSearch {
    /// Nearest matches, nearest first.
    pub results: Vec<SearchResult>,
    /// `true` when the result is shorter than `k` and the filter matches more
    /// live ids than were returned. Raising `ef_search` or `max_ef_search`
    /// can recover them.
    pub beam_capped: bool,
}

// Versioned thread-local visited tracker. `marks[i] == epoch` means visited;
// the epoch is bumped each `search_layer` call, so the per-search work stays
// O(visited) instead of O(N) (which a fresh-bitmap-per-call or HashSet
// becomes at scale). On the rare epoch wrap (every 65k searches with u16
// the buffer is reset once. Buffer is shared across ApproxIndex instances on
// a thread (monotonic epoch keeps cross-index marks distinct) and is
// retained across calls so we pay the allocation cost at most once.
//
// Mirrors the optimization in vanedb-cpp cpp/src/core/approx_index.h.
thread_local! {
    static VISITED: RefCell<VisitedBuffer> = const { RefCell::new(VisitedBuffer::new()) };
}

struct VisitedBuffer {
    marks: Vec<u16>,
    epoch: u16,
}

impl VisitedBuffer {
    const fn new() -> Self {
        Self {
            marks: Vec::new(),
            epoch: 0,
        }
    }

    /// Begin a new search pass over `total` nodes. Returns the epoch tag for
    /// this call; callers compare `marks[i] == ep` to test visited.
    fn begin(&mut self, total: usize) -> u16 {
        if self.marks.len() < total {
            self.marks.resize(total, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            // Wrap: zero the whole buffer, not just the active range. It is
            // shared across every ApproxIndex on this thread and never shrunk, so
            // marks above `total` belong to some larger index and would be
            // read as current once the epoch climbs past them again.
            self.marks.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }
}

/// Wrapper for f32 that implements Ord (needed for BinaryHeap).
#[derive(Debug, Clone, Copy)]
struct FloatOrd(f32);

impl PartialEq for FloatOrd {
    fn eq(&self, other: &Self) -> bool {
        compare_distances(self.0, other.0).is_eq()
    }
}

impl Eq for FloatOrd {}

impl PartialOrd for FloatOrd {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FloatOrd {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        compare_distances(self.0, other.0)
    }
}

pub(super) const MAX_LEVEL: i32 = 32;
const MIN_LEVEL_RANDOM: f64 = 1e-9;

/// Approximate k-nearest-neighbour search over a Hierarchical Navigable
/// Small World graph.
///
/// Search is sub-linear in the corpus, at the cost of occasionally missing a
/// true neighbour. Recall is traded against speed at query time with
/// [`set_ef_search`](Self::set_ef_search) and at build time with
/// [`m`](ApproxIndexBuilder::m) and
/// [`ef_construction`](ApproxIndexBuilder::ef_construction).
///
/// Built through [`ApproxIndex::builder`]. Mutating methods take `&self`; the
/// index is internally synchronised.
pub struct ApproxIndex {
    pub(super) dim: usize,
    pub(super) metric: Metric,
    pub(super) dist_fn: DistanceFn,
    pub(super) max_elements: usize,
    pub(super) m: usize,
    pub(super) m_max: usize,
    pub(super) m_max0: usize,
    pub(super) ef_construction: usize,
    pub(super) ef_search: AtomicUsize,
    pub(super) mult: f64,
    /// Original RNG seed; persisted on save and used to deterministically
    /// rewind the RNG to its post-`count`-inserts state on load.
    pub(super) seed: u64,
    pub(super) inner: RwLock<Inner>,
}

pub(super) struct Inner {
    pub(super) vectors: ChunkedVectors,
    pub(super) ext_ids: Vec<u64>,
    pub(super) id_map: IdMap<usize>,
    pub(super) levels: Vec<i32>,
    pub(super) neighbors: Vec<Vec<Vec<usize>>>,
    pub(super) entry_point: Option<usize>,
    pub(super) max_level: i32,
    pub(super) count: usize,
    /// Tombstones, indexed by internal id. A deleted node keeps its links and
    /// keeps being traversed -- it may be the only path to a live
    /// neighbourhood -- but never appears in a result.
    pub(super) deleted: Vec<bool>,
    /// Live nodes, i.e. `count` minus the tombstones. Kept rather than
    /// recomputed so `len()` stays O(1).
    pub(super) live: usize,
    pub(super) rng: StdRng,
    pub(super) persisted_rng: Option<persistence::RngState>,
    /// Layer-0 spanning-tree parent of each slot, or [`spanning::NO_PARENT`].
    /// Pruning never evicts a tree edge, which is what keeps every stored
    /// node reachable; see [`spanning`]. A function of the graph, so it is
    /// not persisted: a loaded index leaves this empty and the first insert
    /// derives it.
    pub(super) parent: Vec<u32>,
    /// How many children each slot has in that tree; derived with it.
    pub(super) children: Vec<u16>,
}

/// Configures an [`ApproxIndex`] before construction.
pub struct ApproxIndexBuilder {
    dim: usize,
    metric: Metric,
    capacity: usize,
    m: usize,
    ef_construction: usize,
    seed: u64,
}

impl std::fmt::Debug for ApproxIndex {
    /// Identity and size only; the graph sits behind a lock.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApproxIndex")
            .field("dim", &self.dim)
            .field("metric", &self.metric)
            .field("len", &self.len())
            .field("m", &self.m)
            .field("ef_construction", &self.ef_construction)
            .finish()
    }
}

/// Per-query options for [`ApproxIndex::search_with`].
///
/// Build with [`SearchParams::new`] and the setters. The fields are private,
/// so an option added later is not a breaking change; `#[non_exhaustive]`
/// records that intent for readers.
///
/// The lifetime allows a filter to borrow its predicate or ID list for the
/// duration of a query.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SearchParams<'a> {
    pub(crate) ef_search: Option<usize>,
    pub(crate) max_ef_search: Option<usize>,
    pub(crate) filter: Option<Filter<'a>>,
}

impl<'a> SearchParams<'a> {
    /// Options that follow the index's own settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Beam width for this query only, overriding the index's `ef_search`.
    ///
    /// Larger widens the search: better recall, more work. Values below `k`
    /// are raised to `k`, since fewer candidates than results is meaningless.
    pub fn ef_search(mut self, ef: usize) -> Self {
        self.ef_search = Some(ef);
        self
    }

    /// Upper bound on automatic beam widening during filtered search; defaults to 4 × ef_search.
    ///
    /// Raised to at least the initial beam (which is at least `k`), and capped
    /// at the stored slot count. This bounds the beam, not the number of graph
    /// neighbours examined. A selective filter can return fewer than `k` hits.
    pub fn max_ef_search(mut self, ef: usize) -> Self {
        self.max_ef_search = Some(ef);
        self
    }

    /// Attaches an ID filter to restrict results to matching vector IDs.
    pub fn filter(mut self, filter: Filter<'a>) -> Self {
        self.filter = Some(filter);
        self
    }
}

impl ApproxIndex {
    /// Starts configuring an index over vectors of `dim` components.
    ///
    /// Defaults: `capacity` 100_000, `m` 16, `ef_construction` 200, `seed` 42,
    /// and a search beam (`ef_search`) of 50. The last one is the number to
    /// know first — recall is a function of it, so a baseline measured without
    /// setting it was measured at 50.
    pub fn builder(dim: usize, metric: Metric) -> ApproxIndexBuilder {
        ApproxIndexBuilder {
            dim,
            metric,
            capacity: 100_000,
            m: 16,
            ef_construction: 200,
            seed: 42,
        }
    }

    /// Number of vectors in the graph, excluding deleted ones.
    ///
    /// The one Rust spelling of the count (RFC 0011). The C ABI spells it
    /// `vanedb_rs_index_len`, Python `len(index)` and WebAssembly `size()`.
    pub fn len(&self) -> usize {
        self.inner.read().live
    }

    /// Whether the graph holds no vectors.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The capacity this index reserved for.
    ///
    /// A hint, not a limit: storage grows as vectors arrive, so adding beyond
    /// this succeeds. It exists so a known-size bulk load can avoid growth
    /// pauses. The persistence format limits the graph to 100 million stored
    /// slots, including tombstones; compact deleted slots to reclaim room.
    ///
    /// On an index from [`load`](Self::load) this is the file's recorded
    /// capacity, which [`save`](Self::save) raises to the stored slot count
    /// when the index outgrew its hint — the format requires
    /// `count <= capacity`. So a save-and-load of a grown index reports the
    /// count rather than the original hint. Nothing else observes the value.
    pub fn capacity(&self) -> usize {
        self.max_elements
    }

    /// Component count of every vector in this index.
    pub fn dimension(&self) -> usize {
        self.dim
    }

    /// Links a new node receives per layer. The layer-0 cap is `2 * m`.
    ///
    /// Reported for the same reason as [`metric`](Self::metric): a loaded
    /// index read this from the file, and a caller that did not build it has
    /// no other way to know what graph they are searching.
    pub fn m(&self) -> usize {
        self.m
    }

    /// Beam width used while building. Larger values explore more candidates
    /// and increase construction work; measure recall for your data.
    pub fn ef_construction(&self) -> usize {
        self.ef_construction
    }

    /// The seed the level distribution was drawn from.
    ///
    /// Preserved across save and load. This does not promise identical future
    /// graph topology across engines or dependency versions.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The metric this index ranks by.
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Whether a vector is stored under `id`.
    pub fn contains(&self, id: u64) -> bool {
        self.inner.read().id_map.contains_key(&id)
    }

    /// Inserts `vector` under `id`, replacing any existing entry.
    ///
    /// Both halves happen under one write lock, so a concurrent reader never
    /// observes the id missing — `remove` followed by `add` takes the lock
    /// twice and does.
    ///
    /// The old slot is tombstoned rather than overwritten: its graph links
    /// were built for the old vector's position and would be wrong for the
    /// new one. That leaves a slot behind, so a long upsert loop still needs
    /// [`compact`](Self::compact). At the 100 million stored-slot limit, this
    /// returns an error and leaves the existing entry unchanged.
    pub fn upsert(&self, id: u64, vector: &[f32]) -> Result<()> {
        validate_vector(vector, self.dim)?;

        let mut inner = self.inner.write();
        check_slot_growth(inner.count, 1)?;
        if let Some(iid) = inner.id_map.remove(&id) {
            inner.deleted[iid] = true;
            inner.live -= 1;
        }
        self.insert_into(&mut inner, id, vector);
        Ok(())
    }

    /// Number of tombstoned slots: removed vectors whose space has not been
    /// reclaimed.
    ///
    /// Each `remove` leaves one, and re-adding the same id allocates a fresh
    /// slot rather than reusing it — so a long-lived upsert loop grows the
    /// index even at constant [`len`](Self::len). Call [`compact`](Self::compact)
    /// when this gets large relative to `len`.
    pub fn tombstones(&self) -> usize {
        let inner = self.inner.read();
        inner.count - inner.live
    }

    /// Rebuilds the graph without the tombstoned slots, reclaiming their space.
    ///
    /// This is a full rebuild — cost is comparable to constructing the index
    /// from the live vectors — and it takes the write lock throughout, so
    /// concurrent searches block. Ids, vectors and the configured parameters
    /// are preserved; the graph itself is rebuilt, so results may shift
    /// exactly as much as any two independently built graphs differ.
    ///
    /// A tombstone-free index is rebuilt too rather than skipped, so the
    /// result does not depend on how the index got to its current contents.
    pub fn compact(&self) -> Result<()> {
        let mut inner = self.inner.write();
        if inner.count == 0 {
            return Ok(());
        }

        // Snapshot the live entries in slot order, so a compacted index
        // matches one built by inserting them in that order.
        let live: Vec<(u64, Vec<f32>)> = (0..inner.count)
            .filter(|&iid| !inner.deleted[iid])
            .map(|iid| (inner.ext_ids[iid], inner.vectors.get(iid).to_vec()))
            .collect();

        *inner = Inner {
            vectors: ChunkedVectors::with_capacity(self.dim, live.len()),
            ext_ids: Vec::with_capacity(live.len()),
            id_map: IdMap::with_capacity_and_hasher(live.len(), Default::default()),
            levels: Vec::with_capacity(live.len()),
            neighbors: Vec::with_capacity(live.len()),
            deleted: Vec::with_capacity(live.len()),
            live: 0,
            entry_point: None,
            max_level: -1,
            count: 0,
            // Replay from the original seed so a compacted index is the one
            // you would have built from these vectors in this order.
            rng: StdRng::seed_from_u64(self.seed),
            persisted_rng: None,
            parent: Vec::with_capacity(live.len()),
            children: Vec::with_capacity(live.len()),
        };
        for (id, vector) in &live {
            self.insert_into(&mut inner, *id, vector);
        }
        Ok(())
    }

    /// Removes the vector stored under `id`.
    ///
    /// The node is tombstoned rather than unlinked: its edges may be the only
    /// route between live neighbourhoods, so it keeps being traversed and
    /// simply never appears in a result. The id becomes free for reuse.
    ///
    /// Space is not reclaimed. A graph that is mostly tombstones is slower to
    /// search than its live count suggests; rebuild it if that happens.
    pub fn remove(&self, id: u64) -> Result<()> {
        let mut inner = self.inner.write();
        let iid = inner.id_map.remove(&id).ok_or(VaneError::NotFound { id })?;
        debug_assert!(!inner.deleted[iid], "id_map held a tombstoned node");
        inner.deleted[iid] = true;
        inner.live -= 1;
        Ok(())
    }

    /// Returns a copy of the vector stored under `id`.
    pub fn get(&self, id: u64) -> Result<Option<Vec<f32>>> {
        self.get_vector(id)
    }

    /// The vector stored under `id`. Same as [`get`](Self::get), which is the
    /// spelling `FlatIndex` and `DiskIndex` use; both exist so a program is
    /// not tied to one index type (#85).
    pub fn get_vector(&self, id: u64) -> Result<Option<Vec<f32>>> {
        let inner = self.inner.read();
        Ok(inner
            .id_map
            .get(&id)
            .map(|&iid| inner.vectors.get(iid).to_vec()))
    }

    /// Sets the search beam width: higher recovers more true neighbours and
    /// costs more time. Applies to subsequent searches. Default 50.
    ///
    /// **A search uses `max(ef_search, k)`**, so every value at or below `k`
    /// behaves identically — setting 1, 5 or 10 before a `search(_, 10)` gives
    /// the same answers, which reads as the setting being ignored.
    /// [`ef_search`](Self::ef_search) reports the stored value, not the
    /// effective one.
    ///
    /// This value is written into the graph file by [`save`](Self::save) and
    /// restored by [`load`](Self::load), so a tuned index can be shipped
    /// without a separate configuration note. To override the beam for one
    /// query without disturbing the shared setting — which concurrent searches
    /// observe — use [`search_with`](Self::search_with) and [`SearchParams`].
    pub fn set_ef_search(&self, ef: usize) {
        self.ef_search.store(ef, Ordering::Relaxed);
    }

    /// The current search beam width, as set by
    /// [`set_ef_search`](Self::set_ef_search) or restored by
    /// [`load`](Self::load). Default 50.
    pub fn ef_search(&self) -> usize {
        self.ef_search.load(Ordering::Relaxed)
    }

    /// Insert a vector into the HNSW graph.
    ///
    /// Returns an error at 100 million stored slots, including tombstones.
    /// Call [`compact`](Self::compact) to reclaim deleted slots.
    pub fn add(&self, id: u64, vector: &[f32]) -> Result<()> {
        validate_vector(vector, self.dim)?;

        let mut inner = self.inner.write();

        if inner.id_map.contains_key(&id) {
            return Err(VaneError::DuplicateId { id });
        }

        check_slot_growth(inner.count, 1)?;
        self.insert_into(&mut inner, id, vector);
        Ok(())
    }

    /// Insert many vectors under a single lock acquisition. `vectors` is the
    /// row-major concatenation of `ids.len()` vectors of `dimension()` floats.
    /// All-or-nothing: the batch shape, stored-slot limit and every id are
    /// validated before any insert, so an error leaves the index unchanged.
    /// Levels are drawn in batch order, producing the same graph as serial `add`.
    pub fn add_batch(&self, ids: &[u64], vectors: &[f32]) -> Result<()> {
        // Checked: `ids.len() * dim` wraps for absurd dimensions, and a
        // wrapped zero would match an empty slice, accepting a batch that
        // inserts nothing.
        let expected = ids
            .len()
            .checked_mul(self.dim)
            .ok_or(VaneError::InvalidParameter(
                "ids.len() * dim overflows usize",
            ))?;
        if vectors.len() != expected {
            return Err(VaneError::BatchLengthMismatch {
                ids: ids.len(),
                vectors: vectors.len(),
                dim: self.dim,
            });
        }
        validate_finite(vectors, "vector batch")?;

        let mut inner = self.inner.write();

        let mut seen = IdSet::with_capacity_and_hasher(ids.len(), Default::default());
        for &id in ids {
            if inner.id_map.contains_key(&id) || !seen.insert(id) {
                return Err(VaneError::DuplicateId { id });
            }
        }

        check_slot_growth(inner.count, ids.len())?;
        for (&id, chunk) in ids.iter().zip(vectors.chunks_exact(self.dim)) {
            self.insert_into(&mut inner, id, chunk);
        }
        Ok(())
    }

    /// Graph insertion body shared by `add` and `add_batch`. Caller must hold
    /// the write lock and have already validated dimension and id
    /// uniqueness and stored-slot limit — from here on insertion cannot fail.
    fn insert_into(&self, inner: &mut Inner, id: u64, vector: &[f32]) {
        let iid = inner.count;
        if inner.parent.len() != iid {
            // First insert since a load. Searches never need the tree, so a
            // read-only index never pays for it.
            (inner.parent, inner.children) = spanning::derive(
                &inner.neighbors,
                &inner.vectors,
                self.dist_fn,
                spanning::child_limit(self.m),
            );
        }
        inner.count += 1;

        // Storage grows here rather than being pre-sized to capacity, so an
        // empty index costs nothing and the reservation hint is not a ceiling.
        inner.vectors.push(vector);
        inner.deleted.push(false);
        inner.live += 1;
        debug_assert_eq!(
            inner.vectors.len(),
            inner.count,
            "storage and count diverged"
        );
        inner.ext_ids.push(id);
        inner.id_map.insert(id, iid);
        inner.parent.push(spanning::NO_PARENT);
        inner.children.push(0);

        // Generate random level
        let level = Self::get_level(&mut inner.rng, self.mult);
        inner.levels.push(level);

        // Allocate neighbor lists for each layer
        inner
            .neighbors
            .push((0..=level as usize).map(|_| Vec::new()).collect());

        // First vector: set as entry point and return
        if iid == 0 {
            inner.entry_point = Some(0);
            inner.max_level = level;
            return;
        }

        let mut cur_ep = inner.entry_point.unwrap();
        let cur_max_level = inner.max_level;

        // Greedy descent through upper layers (above new node's level)
        for lev in (((level + 1) as usize)..=(cur_max_level as usize)).rev() {
            let d = (self.dist_fn)(inner.vectors.get(cur_ep), vector);
            let mut cur_dist = d;

            let mut changed = true;
            while changed {
                changed = false;
                let neighbor_list = inner.neighbors[cur_ep]
                    .get(lev)
                    .cloned()
                    .unwrap_or_default();
                for &nb in &neighbor_list {
                    let nb_dist = (self.dist_fn)(inner.vectors.get(nb), vector);
                    if compare_distances(nb_dist, cur_dist).is_lt() {
                        cur_dist = nb_dist;
                        cur_ep = nb;
                        changed = true;
                    }
                }
            }
        }

        // Insert at layers from min(level, max_level) down to 0
        let insert_from = std::cmp::min(level, cur_max_level) as usize;
        let mut ep_for_layer = cur_ep;

        for lev in (0..=insert_from).rev() {
            let (results, _) = Self::search_layer::<false>(
                &inner.vectors,
                self.dist_fn,
                &inner.neighbors,
                vector,
                ep_for_layer,
                self.ef_construction,
                lev,
                inner.count,
                // Build links to whatever is nearest, tombstoned or not:
                // excluding them here could disconnect the graph.
                &[],
                None,
                &inner.ext_ids,
            );

            // New nodes get M links; m_for_layer (2M at level 0) is only the
            // overflow cap for existing nodes' reverse links. Mirrors
            // vanedb-cpp add() / hnswlib semantics.
            let m_for_layer = if lev == 0 { self.m_max0 } else { self.m_max };
            let neighbors_to_add =
                Self::select_neighbors(&inner.vectors, self.dist_fn, &results, self.m);

            // Set neighbors for the new node at this layer
            if lev < inner.neighbors[iid].len() {
                inner.neighbors[iid][lev] = neighbors_to_add.iter().map(|&(_, n)| n).collect();
            }

            // Add bidirectional links and prune if needed
            for &(_, nb) in &neighbors_to_add {
                // Ensure neighbor has this layer
                if lev < inner.neighbors[nb].len() {
                    inner.neighbors[nb][lev].push(iid);
                    // Prune if over capacity
                    if inner.neighbors[nb][lev].len() > m_for_layer {
                        let nb_vec = inner.vectors.get(nb);
                        let mut candidates: Vec<(f32, usize)> = inner.neighbors[nb][lev]
                            .iter()
                            .map(|&n| {
                                let d = (self.dist_fn)(nb_vec, inner.vectors.get(n));
                                (d, n)
                            })
                            .collect();
                        candidates.sort_by_key(|a| FloatOrd(a.0));
                        // Keep the m_for_layer closest (plain truncate, no
                        // diversity heuristic). The heuristic here re-scanned
                        // every overflowing list pairwise, costing ~36% of
                        // build time for no measurable recall gain (see PR
                        // benchmarks).
                        if lev == 0 {
                            // The list is one over its cap. Drop the farthest
                            // entry that is not a spanning-tree edge, so the
                            // dropped node keeps a path to it (#299). That is
                            // the farthest entry outright unless the farthest
                            // happens to be a tree edge.
                            let drop = spanning::eviction_index(&inner.parent, nb, &candidates);
                            candidates.remove(drop);
                        } else {
                            candidates.truncate(m_for_layer);
                        }
                        inner.neighbors[nb][lev] = candidates.iter().map(|&(_, n)| n).collect();
                    }
                }
            }

            if lev == 0 {
                self.adopt(inner, iid);
            }

            // Use the closest result as entry point for the next layer down
            if !results.is_empty() {
                ep_for_layer = results[0].1;
            }
        }

        // Update entry point if new level is higher
        if level > cur_max_level {
            inner.entry_point = Some(iid);
            inner.max_level = level;
        }
    }

    /// Gives the node just linked on layer 0 its spanning-tree parent, so no
    /// later pruning can cut it off (#299; see [`spanning`]).
    ///
    /// Normally a selected neighbour kept the reverse link and has room for
    /// a child, and the nearest such neighbour is the parent. Otherwise the
    /// node is chained to the most recently stored node that can take it,
    /// which costs that node a free slot and nobody a neighbour.
    fn adopt(&self, inner: &mut Inner, iid: usize) {
        // How far back to look for a host. The node stored just before this
        // one always qualifies in a graph built by insertion: nothing later
        // has linked to it or become its child. The walk only matters after
        // a load, and stays bounded so an insert cannot turn into a scan.
        const WALK_BACK: usize = 64;

        let limit = spanning::child_limit(self.m);
        let mut parent = spanning::eligible_elder(
            &inner.neighbors,
            &inner.vectors,
            self.dist_fn,
            &inner.children,
            limit,
            iid,
        );
        if parent == spanning::NO_PARENT {
            let Some(host) = (0..iid).rev().take(WALK_BACK).find(|&h| {
                inner.children[h] < limit
                    && (inner.neighbors[h][0].contains(&iid)
                        || inner.neighbors[h][0].len() < self.m_max0)
            }) else {
                return;
            };
            if !inner.neighbors[host][0].contains(&iid) {
                inner.neighbors[host][0].push(iid);
            }
            if !inner.neighbors[iid][0].contains(&host) {
                inner.neighbors[iid][0].push(host);
            }
            // The host is now the only mutual elder with room.
            parent = host as u32;
        }
        inner.parent[iid] = parent;
        inner.children[parent as usize] += 1;
    }

    /// The `k` nearest vectors to `query`, nearest first.
    ///
    /// Approximate: a true neighbour can be missed. Raise the beam width with
    /// [`set_ef_search`](Self::set_ef_search) to trade speed for recall, or
    /// pass it for one query with [`search_with`](Self::search_with).
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>> {
        self.search_with(query, k, &SearchParams::new())
    }

    /// [`search`](Self::search) with per-query options.
    ///
    /// Options given here apply to this call only and leave the index
    /// untouched, so callers with different needs can share one index without
    /// changing each other's results.
    pub fn search_with(
        &self,
        query: &[f32],
        k: usize,
        params: &SearchParams<'_>,
    ) -> Result<Vec<SearchResult>> {
        Ok(self.search_graph(query, k, params, false)?.0)
    }

    /// [`search_with`](Self::search_with) returning a [`FilteredSearch`].
    ///
    /// When a filter is present and the result is shorter than `k`,
    /// [`FilteredSearch::beam_capped`] is `true` if the filter matches more
    /// live ids than were returned, including when it matches fewer than `k`.
    /// Raise `ef_search` or `max_ef_search` in that case. The search itself
    /// does not widen past `max_ef_search`.
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        params: &SearchParams<'_>,
    ) -> Result<FilteredSearch> {
        let (results, beam_capped) = self.search_graph(query, k, params, true)?;
        Ok(FilteredSearch {
            results,
            beam_capped,
        })
    }

    fn search_graph(
        &self,
        query: &[f32],
        k: usize,
        params: &SearchParams<'_>,
        report_cap: bool,
    ) -> Result<(Vec<SearchResult>, bool)> {
        validate_query(query, self.dim, k)?;
        if let Some(ref filter) = params.filter {
            filter.validate()?;
        }
        let inner = self.inner.read();
        if inner.count == 0 {
            return Ok((Vec::new(), false));
        }

        let mut curr = inner.entry_point.unwrap();
        let mut d = (self.dist_fn)(query, inner.vectors.get(curr));

        // Greedy descent through upper layers
        for l in (1..=inner.max_level).rev() {
            let lu = l as usize;
            let mut changed = true;
            while changed {
                changed = false;
                if lu < inner.neighbors[curr].len() {
                    for &n in &inner.neighbors[curr][lu] {
                        let nd = (self.dist_fn)(query, inner.vectors.get(n));
                        if compare_distances(nd, d).is_lt() {
                            d = nd;
                            curr = n;
                            changed = true;
                        }
                    }
                }
            }
        }

        let base_ef = params
            .ef_search
            .unwrap_or_else(|| self.ef_search.load(Ordering::Relaxed))
            .max(k)
            .min(inner.count);
        let max_ef = if params.filter.is_some() {
            params
                .max_ef_search
                .unwrap_or_else(|| base_ef.saturating_mul(4))
                .max(base_ef)
                .min(inner.count)
        } else {
            base_ef
        };
        let mut current_ef = base_ef;
        let filter = params.filter;
        // Select once per query. The unfiltered specialization removes the
        // extra routing heap, predicate checks and visit counter from the
        // inner loop, including when called during graph construction.
        let search_layer = if filter.is_some() {
            Self::search_layer::<true>
        } else {
            Self::search_layer::<false>
        };

        loop {
            // A full-width request must not depend on graph connectivity:
            // reverse-link pruning can strand DOT nodes or cosine islands,
            // including in valid legacy files. Keep loaded topology intact
            // and scan live slots with bounded top-k at this explicit limit.
            if current_ef >= inner.count {
                let results = crate::flat::topk::select(
                    (0..inner.count)
                        .filter(|&iid| !inner.deleted[iid])
                        .filter(|&iid| {
                            filter
                                .as_ref()
                                .is_none_or(|f| f.accepts(inner.ext_ids[iid]))
                        })
                        .map(|iid| {
                            SearchResult::new(
                                inner.ext_ids[iid],
                                (self.dist_fn)(query, inner.vectors.get(iid)),
                            )
                        }),
                    k,
                );
                return Ok((results, false));
            }
            let (top, visited_count) = search_layer(
                &inner.vectors,
                self.dist_fn,
                &inner.neighbors,
                query,
                curr,
                current_ef,
                0,
                inner.count,
                &inner.deleted,
                filter.as_ref(),
                &inner.ext_ids,
            );

            // Stop once `k` matches are found, the beam has reached the cap,
            // or the pass already scored every stored slot (a wider beam
            // cannot reach anything new). `max_ef_search` bounds the beam
            // width alone: comparing the visit count against it would end
            // widening after one pass at default settings, since a single
            // ef=50 pass on an M=16 graph visits far more than 4 x 50 nodes.
            if top.len() >= k || current_ef >= max_ef || visited_count >= inner.count {
                let mut results: Vec<SearchResult> = top
                    .into_iter()
                    .map(|(dist, iid)| SearchResult::new(inner.ext_ids[iid], dist))
                    .collect();
                results.sort();
                results.truncate(k);
                // Compare against what was returned, not against `k`: nine
                // matches and an empty result is a beam that gave up, even
                // though nine could never have filled `k = 10`.
                let beam_capped = report_cap
                    && results.len() < k
                    && filter
                        .as_ref()
                        .is_some_and(|f| live_matches_at_least(&inner, f, results.len() + 1));
                return Ok((results, beam_capped));
            }
            // Beam widening: double beam up to max_ef_search
            current_ef = current_ef.saturating_mul(2).min(max_ef);
        }
    }

    /// Generate a random level using exponential distribution.
    pub(super) fn get_level(rng: &mut StdRng, mult: f64) -> i32 {
        use rand::RngExt;
        let r: f64 = rng.random::<f64>().max(MIN_LEVEL_RANDOM);
        let level = (-r.ln() * mult) as i32;
        // Clamped at both ends: a negative level is later used as
        // `0..=level as usize`, which wraps to a ~2^64 range.
        level.clamp(0, MAX_LEVEL)
    }

    /// Beam search on a single graph layer.
    /// Returns results sorted by distance ascending.
    ///
    /// `total` is the slot count (`inner.count`), tombstones included, and
    /// bounds the thread-local visited bitmap — a tombstoned node still has
    /// links to traverse. It is not the live count; `len` is that.
    /// Caller must guarantee `entry < total`.
    #[allow(clippy::too_many_arguments)]
    fn search_layer<const FILTERED: bool>(
        vectors: &ChunkedVectors,
        dist_fn: DistanceFn,
        neighbors: &[Vec<Vec<usize>>],
        query: &[f32],
        entry: usize,
        ef: usize,
        level: usize,
        total: usize,
        // Tombstones. Deleted nodes still expand the frontier -- their edges
        // may be the only route to a live neighbourhood -- but never occupy a
        // result slot. Empty means nothing is deleted, which is the build path.
        deleted: &[bool],
        filter: Option<&Filter<'_>>,
        ext_ids: &[u64],
    ) -> (Vec<(f32, usize)>, usize) {
        debug_assert!(entry < total, "search_layer: entry out of range");
        debug_assert_eq!(FILTERED, filter.is_some());
        let live = |iid: usize| deleted.get(iid).is_none_or(|d| !d);
        let accepted = |iid: usize| {
            !FILTERED
                || filter
                    .expect("filtered specialization")
                    .accepts(ext_ids[iid])
        };

        VISITED.with(|cell| {
            // A predicate may query another index on this thread. Keep the
            // outer traversal's marks intact by using local scratch space if
            // its thread-local buffer is already borrowed.
            let mut local = VisitedBuffer::new();
            let mut shared = cell.try_borrow_mut().ok();
            let vb = shared.as_deref_mut().unwrap_or(&mut local);
            let epoch = vb.begin(total);
            let mut visited_count = 0usize;

            let entry_dist = dist_fn(vectors.get(entry), query);

            // Min-heap of candidates (closest first)
            let mut candidates: BinaryHeap<Reverse<(FloatOrd, usize)>> = BinaryHeap::new();
            candidates.push(Reverse((FloatOrd(entry_dist), entry)));

            // Max-heap of results (farthest first, capped at ef)
            let mut results: BinaryHeap<(FloatOrd, usize)> = BinaryHeap::new();
            // Filtering affects acceptance only. A separate routing heap
            // preserves the unfiltered beam and makes widening useful when
            // few candidates match. Tombstones remain traversable but do not
            // fill either heap, as in an unfiltered search.
            let mut routing = BinaryHeap::new();
            if live(entry) {
                if FILTERED {
                    routing.push((FloatOrd(entry_dist), entry));
                }
                if accepted(entry) {
                    results.push((FloatOrd(entry_dist), entry));
                }
            }

            vb.marks[entry] = epoch;
            if FILTERED {
                visited_count += 1;
            }

            while let Some(Reverse((FloatOrd(c_dist), c_id))) = candidates.pop() {
                // Stop only once the routing beam contains ef live nodes.
                // Tombstones may be the only route to a live neighbourhood,
                // so stopping before the beam fills could lose reachable hits.
                let beam = if FILTERED { &routing } else { &results };
                if beam.len() >= ef {
                    if let Some(&(FloatOrd(f_dist), _)) = beam.peek() {
                        if compare_distances(c_dist, f_dist).is_gt() {
                            break;
                        }
                    }
                }

                let Some(nb_list) = neighbors[c_id].get(level) else {
                    continue;
                };
                for &nb in nb_list {
                    if vb.marks[nb] == epoch {
                        continue;
                    }
                    vb.marks[nb] = epoch;
                    if FILTERED {
                        visited_count += 1;
                    }

                    let nb_dist = dist_fn(vectors.get(nb), query);

                    let beam = if FILTERED { &routing } else { &results };
                    let should_add = if beam.len() < ef {
                        true
                    } else if let Some(&(FloatOrd(f_dist), _)) = beam.peek() {
                        compare_distances(nb_dist, f_dist).is_lt()
                    } else {
                        true
                    };

                    if should_add {
                        candidates.push(Reverse((FloatOrd(nb_dist), nb)));
                        if FILTERED && live(nb) {
                            routing.push((FloatOrd(nb_dist), nb));
                            if routing.len() > ef {
                                routing.pop();
                            }
                        }
                    }
                    // Every scored live node can be a useful filtered hit,
                    // even when it falls outside the unfiltered routing beam.
                    // Keep the same admission rule as routing on unfiltered
                    // calls, including equal-distance ties.
                    let can_improve = if FILTERED {
                        results.len() < ef
                            || results.peek().is_some_and(|&(FloatOrd(f_dist), _)| {
                                compare_distances(nb_dist, f_dist).is_lt()
                            })
                    } else {
                        should_add
                    };
                    if can_improve && live(nb) && accepted(nb) {
                        results.push((FloatOrd(nb_dist), nb));
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }

            // Convert to sorted vec (ascending distance)
            let mut result_vec: Vec<(f32, usize)> = results
                .into_iter()
                .map(|(FloatOrd(d), id)| (d, id))
                .collect();
            result_vec.sort_by_key(|a| FloatOrd(a.0));
            (result_vec, visited_count)
        })
    }

    /// Heuristic neighbor selection (Algorithm 4 from HNSW paper).
    fn select_neighbors(
        vectors: &ChunkedVectors,
        dist_fn: DistanceFn,
        candidates: &[(f32, usize)],
        m: usize,
    ) -> Vec<(f32, usize)> {
        if candidates.len() <= m {
            return candidates.to_vec();
        }

        let mut sorted = candidates.to_vec();
        sorted.sort_by_key(|a| FloatOrd(a.0));

        let mut selected: Vec<(f32, usize)> = Vec::with_capacity(m);
        let mut remaining: Vec<(f32, usize)> = Vec::new();

        for &(dist, cid) in &sorted {
            if selected.len() >= m {
                break;
            }

            // Heuristic: include only if not closer to any already-selected neighbor
            let is_diverse = selected.iter().all(|&(_, sid)| {
                let inter_dist = dist_fn(vectors.get(cid), vectors.get(sid));
                !compare_distances(inter_dist, dist).is_lt()
            });

            if is_diverse {
                selected.push((dist, cid));
            } else {
                remaining.push((dist, cid));
            }
        }

        // Fill remaining slots with closest candidates not yet selected
        if selected.len() < m {
            let selected_set: HashSet<usize> = selected.iter().map(|&(_, id)| id).collect();
            for &(dist, cid) in &remaining {
                if selected.len() >= m {
                    break;
                }
                if !selected_set.contains(&cid) {
                    selected.push((dist, cid));
                }
            }
        }

        selected
    }
}

impl std::fmt::Debug for ApproxIndexBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApproxIndexBuilder")
            .field("dim", &self.dim)
            .field("metric", &self.metric)
            .field("capacity", &self.capacity)
            .field("m", &self.m)
            .field("ef_construction", &self.ef_construction)
            .field("seed", &self.seed)
            .finish()
    }
}

fn live_matches_at_least(inner: &Inner, filter: &Filter<'_>, n: usize) -> bool {
    let mut matched = 0usize;
    match filter {
        Filter::Allow(ids) => {
            for &id in *ids {
                if inner.id_map.contains_key(&id) {
                    matched += 1;
                    if matched >= n {
                        return true;
                    }
                }
            }
        }
        Filter::Deny(ids) => {
            for iid in 0..inner.count {
                if !inner.deleted[iid] && ids.binary_search(&inner.ext_ids[iid]).is_err() {
                    matched += 1;
                    if matched >= n {
                        return true;
                    }
                }
            }
        }
        Filter::Predicate(pred) => {
            for iid in 0..inner.count {
                if !inner.deleted[iid] && pred(inner.ext_ids[iid]) {
                    matched += 1;
                    if matched >= n {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Level-generation constant, derived entirely from `m`.
pub(super) fn derive_mult(m: usize) -> f64 {
    if m > 1 {
        1.0 / (m as f64).ln()
    } else {
        1.0
    }
}

impl ApproxIndexBuilder {
    /// Vectors to reserve room for. A hint, not a ceiling: chunks are
    /// allocated as vectors arrive and adding beyond this succeeds.
    pub fn capacity(mut self, cap: usize) -> Self {
        self.capacity = cap;
        self
    }

    /// Links kept per node. Larger graphs recall better and cost more memory
    /// and build time. Default 16.
    ///
    /// # Errors
    ///
    /// `build` returns [`VaneError::InvalidParameter`] for `m < 2`: a node with
    /// fewer than two links cannot form a navigable graph. Note the contrast
    /// with [`ef_construction`](Self::ef_construction), which clamps rather
    /// than rejecting.
    pub fn m(mut self, m: usize) -> Self {
        self.m = m;
        self
    }

    /// Beam width used while building. Larger yields a better-connected graph
    /// and a slower build; it does not affect query cost. Default 200.
    ///
    /// **Values below `m` are raised to `m`.** A beam narrower than the number
    /// of links being chosen cannot fill them, so the request is not
    /// meaningful — but the clamp is silent, and tuning for build speed by
    /// setting this to 8 under the default `m` of 16 leaves it at 16 with no
    /// indication. [`ApproxIndex::ef_construction`] reports the effective
    /// value. Unlike [`m`](Self::m), an out-of-range value here is not an
    /// error.
    pub fn ef_construction(mut self, ef: usize) -> Self {
        self.ef_construction = ef;
        self
    }

    /// Seeds the level-assignment RNG. A fixed seed makes construction
    /// reproducible. Default 42.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Allocates the graph and returns the index.
    ///
    /// # Errors
    ///
    /// Returns [`VaneError::ZeroDimension`] if `dim` is zero, or
    /// [`VaneError::InvalidParameter`] if a graph parameter is out of range or
    /// implies an allocation that would overflow.
    pub fn build(self) -> Result<ApproxIndex> {
        if self.dim == 0 {
            return Err(VaneError::ZeroDimension);
        }
        // A dimension whose byte size overflows can never hold a vector, and
        // would wrap to zero in the chunk sizing, dividing by zero.
        if self.dim.checked_mul(std::mem::size_of::<f32>()).is_none() {
            return Err(VaneError::InvalidParameter(
                "dim * size_of::<f32>() overflows usize",
            ));
        }
        if self.capacity == 0 {
            return Err(VaneError::InvalidParameter("capacity must be > 0"));
        }
        if self.m < 2 {
            return Err(VaneError::InvalidParameter("M must be >= 2"));
        }
        let ef_construction = self.ef_construction.max(self.m);
        let mult = derive_mult(self.m);
        // Derived sizes are checked before any allocation: unchecked `m * 2`
        // and `capacity * dim` panicked on overflow, which a fallible builder
        // must not do — and which aborts the host process when the C ABI calls
        // it (#43).
        let m_max0 = self
            .m
            .checked_mul(2)
            .ok_or(VaneError::InvalidParameter("M * 2 overflows usize"))?;
        // capacity is a reserve hint, not a ceiling: storage grows as vectors
        // arrive. Nothing is allocated until the first insert, so an unused
        // index costs nothing however large the hint (#90).
        self.capacity
            .checked_mul(self.dim)
            .ok_or(VaneError::InvalidParameter(
                "capacity * dim overflows usize",
            ))?;
        if self.capacity > MAX_ELEMENTS {
            return Err(VaneError::InvalidParameter(
                "capacity exceeds the maximum this engine accepts",
            ));
        }
        let vectors = ChunkedVectors::with_capacity(self.dim, self.capacity);

        Ok(ApproxIndex {
            dim: self.dim,
            metric: self.metric,
            dist_fn: distance_fn(self.metric),
            max_elements: self.capacity,
            m: self.m,
            m_max: self.m,
            m_max0,
            ef_construction,
            ef_search: AtomicUsize::new(50),
            mult,
            seed: self.seed,
            inner: RwLock::new(Inner {
                vectors,
                ext_ids: Vec::with_capacity(self.capacity.min(RESERVE_CAP)),
                id_map: IdMap::default(),
                levels: Vec::with_capacity(self.capacity.min(RESERVE_CAP)),
                neighbors: Vec::with_capacity(self.capacity.min(RESERVE_CAP)),
                deleted: Vec::with_capacity(self.capacity.min(RESERVE_CAP)),
                live: 0,
                entry_point: None,
                max_level: -1,
                count: 0,
                rng: StdRng::seed_from_u64(self.seed),
                persisted_rng: None,
                parent: Vec::new(),
                children: Vec::new(),
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_defaults() {
        let idx = ApproxIndex::builder(128, Metric::Cosine).build().unwrap();
        assert_eq!(idx.dimension(), 128);
        assert_eq!(idx.capacity(), 100_000);
        assert!(idx.is_empty());
        assert_eq!(idx.len(), 0);
        assert_eq!(idx.ef_search(), 50);
    }

    #[test]
    fn builder_custom_params() {
        let idx = ApproxIndex::builder(64, Metric::L2)
            .capacity(1000)
            .m(32)
            .ef_construction(400)
            .seed(123)
            .build()
            .unwrap();
        assert_eq!(idx.capacity(), 1000);
    }

    #[test]
    fn builder_rejects_zero_dim() {
        assert!(ApproxIndex::builder(0, Metric::L2).build().is_err());
    }

    #[test]
    fn builder_rejects_zero_capacity() {
        assert!(ApproxIndex::builder(64, Metric::L2)
            .capacity(0)
            .build()
            .is_err());
    }

    #[test]
    fn builder_rejects_m_below_2() {
        assert!(ApproxIndex::builder(64, Metric::L2).m(1).build().is_err());
    }

    #[test]
    fn set_ef_search() {
        let idx = ApproxIndex::builder(64, Metric::L2).build().unwrap();
        idx.set_ef_search(100);
        assert_eq!(idx.ef_search(), 100);
    }

    #[test]
    fn add_single_vector() {
        let idx = ApproxIndex::builder(3, Metric::L2)
            .capacity(100)
            .build()
            .unwrap();
        idx.add(1, &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(idx.len(), 1);
        assert!(idx.contains(1));
        assert_eq!(idx.get_vector(1).unwrap().unwrap(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn add_multiple_vectors() {
        let idx = ApproxIndex::builder(3, Metric::L2)
            .capacity(100)
            .build()
            .unwrap();
        for i in 0..50u64 {
            idx.add(i, &[i as f32, 0.0, 0.0]).unwrap();
        }
        assert_eq!(idx.len(), 50);
        for i in 0..50u64 {
            assert!(idx.contains(i));
        }
    }

    #[test]
    fn add_rejects_duplicate() {
        let idx = ApproxIndex::builder(3, Metric::L2)
            .capacity(100)
            .build()
            .unwrap();
        idx.add(1, &[1.0, 2.0, 3.0]).unwrap();
        assert!(idx.add(1, &[4.0, 5.0, 6.0]).is_err());
    }

    #[test]
    fn add_rejects_wrong_dim() {
        let idx = ApproxIndex::builder(3, Metric::L2)
            .capacity(100)
            .build()
            .unwrap();
        assert!(idx.add(1, &[1.0, 2.0]).is_err());
    }

    #[test]
    fn adding_past_the_capacity_hint_grows_instead_of_failing() {
        let idx = ApproxIndex::builder(2, Metric::L2)
            .capacity(2)
            .build()
            .unwrap();
        for i in 0..50u64 {
            idx.add(i, &[i as f32, i as f32])
                .expect("capacity is a hint, not a ceiling");
        }
        assert_eq!(idx.len(), 50);
        // The graph must still be usable well past the hint.
        let hits = idx.search(&[49.0, 49.0], 1).unwrap();
        assert_eq!(hits[0].id, 49);
    }

    // Exercise the real public mutation paths at the format boundary without
    // allocating 100 million nodes. Restore the simulated count before checking
    // the graph, so any partial mutation remains observable.
    fn rejects_growth_unchanged(count: usize, operation: impl FnOnce(&ApproxIndex) -> Result<()>) {
        let index = ApproxIndex::builder(1, Metric::L2)
            .capacity(1)
            .build()
            .unwrap();
        index.add(7, &[1.0]).unwrap();
        let snapshot = || {
            let inner = index.inner.read();
            let mut bytes = Vec::new();
            graph_format::write(&mut bytes, &index, &inner).unwrap();
            bytes
        };
        let before = snapshot();
        index.inner.write().count = count;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| operation(&index)));
        let after_count = index.inner.read().count;
        index.inner.write().count = 1;
        assert!(matches!(
            result.expect("growth must return an error, not panic"),
            Err(VaneError::InvalidParameter(_))
        ));
        assert_eq!(after_count, count);
        assert_eq!(snapshot(), before, "failed growth changed the graph");
        assert_eq!(index.get_vector(7).unwrap().unwrap(), [1.0]);
    }

    #[test]
    fn stored_slot_limit_accepts_the_boundary_and_rejects_overflow() {
        assert!(check_slot_growth(MAX_ELEMENTS - 1, 1).is_ok());
        assert!(check_slot_growth(MAX_ELEMENTS, 0).is_ok());
        assert!(check_slot_growth(MAX_ELEMENTS, 1).is_err());
        assert!(check_slot_growth(usize::MAX, 1).is_err());
    }

    #[test]
    fn add_rejects_the_persistence_slot_limit_without_mutation() {
        rejects_growth_unchanged(MAX_ELEMENTS, |index| index.add(8, &[2.0]));
    }

    #[test]
    fn batch_rejects_the_persistence_slot_limit_atomically() {
        rejects_growth_unchanged(MAX_ELEMENTS - 1, |index| {
            index.add_batch(&[8, 9], &[2.0, 3.0])
        });
    }

    #[test]
    fn upsert_rejects_the_persistence_slot_limit_without_deleting_the_old_id() {
        rejects_growth_unchanged(MAX_ELEMENTS, |index| index.upsert(7, &[2.0]));
        rejects_growth_unchanged(MAX_ELEMENTS, |index| index.upsert(8, &[2.0]));
    }

    #[test]
    fn search_finds_exact_match() {
        let idx = ApproxIndex::builder(3, Metric::L2)
            .capacity(100)
            .seed(42)
            .build()
            .unwrap();
        idx.add(1, &[0.0, 0.0, 0.0]).unwrap();
        idx.add(2, &[10.0, 10.0, 10.0]).unwrap();
        idx.add(3, &[20.0, 20.0, 20.0]).unwrap();

        let results = idx.search(&[0.0, 0.0, 0.0], 1).unwrap();
        assert_eq!(results[0].id, 1);
        assert!(results[0].distance < 1e-6);
    }

    #[test]
    fn search_returns_k_results() {
        let idx = ApproxIndex::builder(2, Metric::L2)
            .capacity(100)
            .seed(42)
            .build()
            .unwrap();
        for i in 0..20u64 {
            idx.add(i, &[i as f32, 0.0]).unwrap();
        }
        let results = idx.search(&[5.0, 0.0], 3).unwrap();
        assert_eq!(results.len(), 3);
    }

    #[test]
    fn search_empty_index() {
        let idx = ApproxIndex::builder(3, Metric::L2)
            .capacity(100)
            .build()
            .unwrap();
        let results = idx.search(&[1.0, 2.0, 3.0], 5).unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn search_wrong_dimension() {
        let idx = ApproxIndex::builder(3, Metric::L2)
            .capacity(100)
            .build()
            .unwrap();
        assert!(idx.search(&[1.0, 2.0], 5).is_err());
    }

    #[test]
    fn filtered_search_with_beam_widening() {
        let idx = ApproxIndex::builder(1, Metric::L2)
            .seed(42)
            .build()
            .unwrap();
        let n = 128;
        for i in 0..n {
            idx.add(i as u64, &[i as f32]).unwrap();
        }
        // A line graph makes each beam's reach deterministic: from ID 0,
        // width 2 scores IDs 0..=2; widening must discover ID 4 through
        // rejected nodes. A separate routing beam prevents a reject-all
        // predicate from turning this query into a full graph scan.
        {
            let mut inner = idx.inner.write();
            inner.neighbors = (0..n)
                .map(|i| vec![(i + 1..(i + 2).min(n)).collect()])
                .collect();
            inner.levels.fill(0);
            inner.entry_point = Some(0);
            inner.max_level = 0;
        }
        let allowed = [4];
        let params = SearchParams::new()
            .filter(Filter::Allow(&allowed))
            .ef_search(2)
            .max_ef_search(2);

        assert!(idx.search_with(&[0.0], 1, &params).unwrap().is_empty());
        let results = idx
            .search_with(&[0.0], 1, &params.max_ef_search(8))
            .unwrap();
        assert_eq!(results, vec![SearchResult::new(4, 16.0)]);

        let calls = AtomicUsize::new(0);
        let reject = |_: u64| {
            calls.fetch_add(1, Ordering::Relaxed);
            false
        };
        let params = SearchParams::new()
            .filter(Filter::Predicate(&reject))
            .ef_search(2)
            .max_ef_search(8);
        assert!(idx.search_with(&[0.0], 1, &params).unwrap().is_empty());
        assert_eq!(calls.load(Ordering::Relaxed), 3 + 5 + 9);

        // Deleted nodes must remain usable as bridges as well.
        idx.remove(1).unwrap();
        idx.remove(2).unwrap();
        let params = SearchParams::new()
            .filter(Filter::Allow(&allowed))
            .ef_search(4)
            .max_ef_search(4);
        assert_eq!(idx.search_with(&[0.0], 1, &params).unwrap(), results);

        // Test with empty index
        let empty_idx = ApproxIndex::builder(1, Metric::L2).build().unwrap();
        let empty_res = empty_idx.search_with(&[0.0], 5, &params).unwrap();
        assert!(empty_res.is_empty());

        // Test invalid filter validation
        let invalid_allow = [50, 10];
        let bad_params = SearchParams::new().filter(Filter::Allow(&invalid_allow));
        assert!(idx.search_with(&[0.0], 5, &bad_params).is_err());
    }

    // --- #299: every stored vector stays reachable -------------------------

    fn normal(rng: &mut StdRng) -> f32 {
        use rand::RngExt;
        let u1: f64 = rng.random::<f64>().max(1e-12);
        let u2: f64 = rng.random::<f64>();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }

    /// `n` points around four far-apart centres: the data that stranded
    /// nodes under DOT and built islands under cosine.
    fn clustered(seed: u64, n: usize, dim: usize) -> Vec<f32> {
        use rand::RngExt;
        let mut rng = StdRng::seed_from_u64(seed);
        let centres: Vec<f32> = (0..4 * dim).map(|_| normal(&mut rng) * 5.0).collect();
        let mut out = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let c = rng.random_range(0..4);
            for d in 0..dim {
                out.push(centres[c * dim + d] + normal(&mut rng) * 0.05);
            }
        }
        out
    }

    fn build_clustered(metric: Metric, seed: u64, n: usize, dim: usize) -> ApproxIndex {
        let vectors = clustered(seed, n, dim);
        let idx = ApproxIndex::builder(dim, metric)
            .m(16)
            .ef_construction(100)
            .seed(seed)
            .build()
            .unwrap();
        let ids: Vec<u64> = (0..n as u64).collect();
        idx.add_batch(&ids, &vectors).unwrap();
        idx
    }

    fn assert_layer0_connected(idx: &ApproxIndex, context: &str) {
        let inner = idx.inner.read();
        let entry = inner.entry_point.unwrap();
        assert_eq!(
            spanning::disconnected(&inner.neighbors, entry),
            (0, 0),
            "{context}: (unreachable from the entry, cannot reach the entry)"
        );
        let widest = inner.neighbors.iter().map(|l| l[0].len()).max().unwrap();
        assert!(
            widest <= idx.m_max0,
            "{context}: layer-0 degree {widest} over the cap {}",
            idx.m_max0
        );
    }

    #[test]
    fn construction_never_strands_a_stored_vector() {
        for (metric, dim) in [
            (Metric::Dot, 8),
            (Metric::Dot, 2),
            (Metric::Cosine, 2),
            (Metric::L2, 8),
        ] {
            for seed in 0..6 {
                let idx = build_clustered(metric, seed, 400, dim);
                assert_layer0_connected(&idx, &format!("{metric:?} dim {dim} seed {seed}"));
            }
        }
    }

    #[test]
    fn a_beam_one_short_of_the_corpus_returns_everything_it_asked_for() {
        // The issue's public-API symptom. A beam of `n` takes the exact
        // scan, so ask for `n - 1`: that still walks the graph.
        let n = 400;
        let idx = build_clustered(Metric::Dot, 0, n, 8);
        let params = SearchParams::new().ef_search(n - 1);
        let found = idx.search_with(&[1.0; 8], n - 1, &params).unwrap();
        assert_eq!(found.len(), n - 1);
    }

    #[test]
    fn large_clustered_cosine_graph_stays_connected() {
        // Four-fifths of this graph was unreachable from its entry point.
        let idx = build_clustered(Metric::Cosine, 1, 5_000, 2);
        assert_layer0_connected(&idx, "cosine 5k");
    }

    #[test]
    fn inserts_after_a_reload_keep_the_graph_connected() {
        let (n, dim) = (300, 8);
        let idx = build_clustered(Metric::Dot, 3, n, dim);
        let loaded = ApproxIndex::from_bytes(&idx.to_bytes().unwrap()).unwrap();
        assert_eq!(
            loaded.inner.read().neighbors,
            idx.inner.read().neighbors,
            "loading must not rewrite the graph"
        );
        let more = clustered(99, n, dim);
        let ids: Vec<u64> = (n as u64..2 * n as u64).collect();
        loaded.add_batch(&ids, &more).unwrap();
        assert_layer0_connected(&loaded, "after reload and 300 more inserts");
    }

    #[test]
    fn compact_reconnects_a_graph_that_was_saved_stranded() {
        let idx = build_clustered(Metric::Dot, 5, 200, 8);
        {
            // Reproduce what an older release left behind: no node lists 17.
            let mut inner = idx.inner.write();
            for list in inner.neighbors.iter_mut() {
                list[0].retain(|&n| n != 17);
            }
            let entry = inner.entry_point.unwrap();
            assert_ne!(spanning::disconnected(&inner.neighbors, entry).0, 0);
        }
        idx.compact().unwrap();
        assert_layer0_connected(&idx, "after compact");
        assert_eq!(idx.len(), 200);
    }

    #[test]
    fn the_tree_is_a_function_of_the_graph() {
        // What insertion recorded must be what a reader derives, or an index
        // resumed from a file would prune differently from one never saved.
        for metric in [Metric::Dot, Metric::Cosine, Metric::L2] {
            let idx = build_clustered(metric, 2, 400, 8);
            let inner = idx.inner.read();
            let limit = spanning::child_limit(idx.m);
            let (parent, children) =
                spanning::derive(&inner.neighbors, &inner.vectors, idx.dist_fn, limit);
            assert_eq!(inner.parent, parent, "{metric:?}");
            assert_eq!(inner.children, children, "{metric:?}");
            assert_eq!(inner.parent[0], spanning::NO_PARENT, "slot 0 is the root");
            assert!(
                inner.parent[1..]
                    .iter()
                    .enumerate()
                    .all(|(i, &p)| (p as usize) < i + 1),
                "{metric:?}: every other node has an elder parent"
            );
            assert!(
                inner.children.iter().all(|&c| c <= limit),
                "{metric:?}: no node takes more than {limit} children"
            );
        }
    }

    #[test]
    fn deriving_never_leaves_a_node_with_a_mutual_elder_unprotected() {
        // With m = 4 a node takes two children. Slots 1 to 3 all have slot 0
        // as their only mutual elder, a shape insertion never produces but a
        // file read with a different distance kernel can. Slot 3 must still
        // be protected, over the limit, rather than left with no parent.
        let idx = ApproxIndex::builder(2, Metric::L2).m(4).build().unwrap();
        for (id, v) in [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
            .iter()
            .enumerate()
        {
            idx.add(id as u64, v).unwrap();
        }
        let mut inner = idx.inner.write();
        inner.neighbors[0][0] = vec![1, 2, 3];
        for layers in &mut inner.neighbors[1..4] {
            layers[0] = vec![0];
        }
        let limit = spanning::child_limit(idx.m);
        assert_eq!(limit, 2);
        let (parent, children) =
            spanning::derive(&inner.neighbors, &inner.vectors, idx.dist_fn, limit);
        assert_eq!(parent, vec![spanning::NO_PARENT, 0, 0, 0]);
        assert_eq!(children, vec![3, 0, 0, 0]);
    }

    /// DOT vectors whose norms span two orders of magnitude: a few become
    /// everyone's nearest neighbour.
    fn uneven_norms(seed: u64, n: usize, dim: usize) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut out = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let scale = normal(&mut rng).exp();
            for _ in 0..dim {
                out.push(normal(&mut rng) * scale);
            }
        }
        out
    }

    #[test]
    fn reachability_does_not_cost_dot_recall() {
        // Protecting edges must not crowd the high-norm nodes that DOT
        // navigation runs through. An earlier form of the fix let them fill
        // with protected children; recall on this data fell from 1.0 to 0.3.
        let (n, dim, k) = (6_000, 16, 10);
        let vectors = uneven_norms(11, n, dim);
        let idx = ApproxIndex::builder(dim, Metric::Dot)
            .m(16)
            .ef_construction(100)
            .seed(11)
            .build()
            .unwrap();
        let flat = crate::FlatIndex::new(dim, Metric::Dot).unwrap();
        let ids: Vec<u64> = (0..n as u64).collect();
        idx.add_batch(&ids, &vectors).unwrap();
        flat.add_batch(&ids, &vectors).unwrap();
        assert_layer0_connected(&idx, "dot uneven norms");

        let queries = uneven_norms(12, 100, dim);
        let (mut hit, mut want) = (0, 0);
        for q in queries.chunks(dim) {
            let truth: Vec<u64> = flat.search(q, k).unwrap().iter().map(|r| r.id).collect();
            let got = idx.search(q, k).unwrap();
            hit += got.iter().filter(|r| truth.contains(&r.id)).count();
            want += truth.len();
        }
        let recall = hit as f64 / want as f64;
        assert!(recall >= 0.97, "recall@{k} {recall:.3} at the default beam");
    }

    #[test]
    fn the_child_limit_is_an_eighth_of_m_and_at_least_two() {
        // The C++ engine pins the same table; keep them in step.
        let limits: Vec<u16> = [2, 4, 8, 12, 15, 16, 23, 24, 32, 64]
            .iter()
            .map(|&m| spanning::child_limit(m))
            .collect();
        assert_eq!(limits, [2, 2, 2, 2, 2, 2, 2, 3, 4, 8]);
    }

    #[test]
    fn a_small_m_tree_is_not_the_insertion_order() {
        // With a child limit of one the only eligible parent is the node
        // stored last, so every node's parent is its predecessor and the
        // protected edges crowd out real neighbours (0.2.0-rc.3, m < 16).
        // DOT over norms this uneven is left out: there the few high-norm
        // nodes fill up and chaining is the intended path for most nodes.
        // The quarter is a margin for this data (at most 7.5% here), not a
        // property of the engine: Gaussian L2 at 20k x 64, m = 4 chains 39%.
        let (n, dim) = (4_000, 16);
        for m in [4, 8, 12, 16] {
            for metric in [Metric::L2, Metric::Cosine] {
                let idx = ApproxIndex::builder(dim, metric)
                    .m(m)
                    .ef_construction(100)
                    .seed(5)
                    .build()
                    .unwrap();
                let ids: Vec<u64> = (0..n as u64).collect();
                idx.add_batch(&ids, &uneven_norms(5, n, dim)).unwrap();
                assert_layer0_connected(&idx, "small m");
                let inner = idx.inner.read();
                let chained = (1..n)
                    .filter(|&i| inner.parent[i] as usize == i - 1)
                    .count();
                assert!(
                    chained * 4 < n,
                    "m={m} {metric:?}: {chained} of {n} nodes hang off their predecessor"
                );
            }
        }
    }

    #[test]
    fn duplicate_vectors_stay_connected_without_a_scan() {
        // Every node ties with every other, so pruning drops most new nodes
        // from every list and they take the chained path.
        let (n, dim) = (3_000, 4);
        let idx = ApproxIndex::builder(dim, Metric::L2)
            .m(4)
            .seed(1)
            .build()
            .unwrap();
        let ids: Vec<u64> = (0..n as u64).collect();
        idx.add_batch(&ids, &vec![1.0; n * dim]).unwrap();
        assert_layer0_connected(&idx, "identical vectors");
    }
}
