import vanedb
import copy
import enum
import os
import pickle
import sys
import tempfile

import pytest


def test_version():
    # Compared against the distribution's own metadata rather than a literal:
    # a literal has to be edited on every bump, and silently passed while
    # __version__ and the wheel metadata disagreed. Version() normalises, so
    # the SemVer and PEP 440 spellings of a prerelease (0.1.0-rc.1 and
    # 0.1.0rc1) compare equal.
    from importlib.metadata import version

    from packaging.version import Version

    assert Version(vanedb.__version__) == Version(version("vanedb"))


# --- FlatIndex ---

def test_batch_validates_width_before_reserving_storage():
    store = vanedb.FlatIndex(sys.maxsize // 2)
    with pytest.raises(ValueError, match="dimension mismatch"):
        store.add_batch([1], [[]])
    assert len(store) == 0
    store.add_batch([], [])
    assert len(store) == 0


def test_vector_store_basic():
    store = vanedb.FlatIndex(3)
    store.add(1, [1.0, 2.0, 3.0])
    store.add(2, [4.0, 5.0, 6.0])
    assert len(store) == 2
    assert store.dimension == 3
    assert store.contains(1)
    assert not store.contains(99)


def test_vector_store_get():
    store = vanedb.FlatIndex(3)
    store.add(1, [1.0, 2.0, 3.0])
    assert store.get(1) == [1.0, 2.0, 3.0]


def test_vector_store_search():
    store = vanedb.FlatIndex(2)
    store.add(1, [0.0, 0.0])
    store.add(2, [1.0, 0.0])
    store.add(3, [10.0, 10.0])
    results = store.search([0.0, 0.1], 2)
    assert len(results) == 2
    assert results[0][0] == 1  # closest


def test_vector_store_cosine():
    store = vanedb.FlatIndex(2, vanedb.Metric.COSINE)
    store.add(1, [1.0, 0.0])
    store.add(2, [0.0, 1.0])
    results = store.search([0.9, 0.1], 1)
    assert results[0][0] == 1


def test_vector_store_remove():
    store = vanedb.FlatIndex(2)
    store.add(1, [1.0, 2.0])
    store.add(2, [3.0, 4.0])
    store.remove(1)
    assert len(store) == 1
    assert not store.contains(1)
    assert store.contains(2)


def test_vector_store_errors():
    store = vanedb.FlatIndex(3)
    try:
        store.add(1, [1.0, 2.0])  # wrong dim
        assert False, "Should have raised"
    except ValueError:
        pass

    store.add(1, [1.0, 2.0, 3.0])
    try:
        store.add(1, [4.0, 5.0, 6.0])  # duplicate
        assert False, "Should have raised"
    except ValueError:
        pass


# --- ApproxIndex ---

def test_hnsw_basic():
    idx = vanedb.ApproxIndex(3, capacity=100)
    idx.add(1, [1.0, 0.0, 0.0])
    idx.add(2, [0.0, 1.0, 0.0])
    assert len(idx) == 2
    assert idx.dimension == 3
    assert idx.capacity == 100
    assert idx.contains(1)


def test_hnsw_search():
    idx = vanedb.ApproxIndex(3, capacity=100)
    idx.add(1, [0.0, 0.0, 0.0])
    idx.add(2, [10.0, 10.0, 10.0])
    results = idx.search([0.0, 0.0, 0.0], 1)
    assert results[0][0] == 1
    assert results[0][1] < 1e-6  # exact match


def test_hnsw_save_load():
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        path = f.name

    try:
        idx = vanedb.ApproxIndex(4, capacity=100, seed=42)
        for i in range(20):
            idx.add(i, [float(i)] * 4)
        idx.save(path)

        loaded = vanedb.ApproxIndex.load(path)
        assert len(loaded) == 20
        assert loaded.get_vector(5) == [5.0, 5.0, 5.0, 5.0]

        # Search results should match
        r1 = idx.search([5.5] * 4, 3)
        r2 = loaded.search([5.5] * 4, 3)
        assert [r[0] for r in r1] == [r[0] for r in r2]

        payload = idx.to_bytes()
        assert payload[:4] == b"VNDB"
        from_bytes = vanedb.ApproxIndex.from_bytes(payload)
        assert [r[0] for r in from_bytes.search([5.5] * 4, 3)] == [r[0] for r in r1]
        assert from_bytes.to_bytes() == payload
    finally:
        os.unlink(path)


def test_hnsw_ef_search():
    idx = vanedb.ApproxIndex(3, capacity=100)
    assert idx.ef_search == 50  # default
    idx.ef_search = 200
    assert idx.ef_search == 200


def test_hnsw_grows_past_the_capacity_hint():
    """capacity reserves; it does not cap."""
    idx = vanedb.ApproxIndex(3, capacity=2)
    for i in range(20):
        idx.add(i, [float(i)] * 3)
    assert len(idx) == 20
    assert idx.search([19.0, 19.0, 19.0], 1)[0][0] == 19


def test_hnsw_errors():
    idx = vanedb.ApproxIndex(3, capacity=2)
    idx.add(0, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        idx.add(0, [1.0, 1.0, 1.0])  # duplicate id
    with pytest.raises(ValueError):
        idx.add(1, [1.0, 1.0])  # wrong dimension


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_vectors_and_queries_are_rejected(value):
    store = vanedb.FlatIndex(2)
    with pytest.raises(ValueError, match="finite"):
        store.add(1, [value, 0.0])
    assert len(store) == 0

    store.add(2, [0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        store.search([value, 0.0], 1)

    index = vanedb.ApproxIndex(2, capacity=4)
    with pytest.raises(ValueError, match="finite"):
        index.add(1, [value, 0.0])
    assert len(index) == 0


def test_count_spellings_agree():
    """Both engines must answer "how many vectors?" the same way (#85)."""
    store = vanedb.FlatIndex(2)
    index = vanedb.ApproxIndex(2, capacity=10)
    for i, v in enumerate([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]):
        store.add(i, v)
        index.add(i, v)
    assert len(store) == store.size() == 3
    assert len(index) == index.size() == 3


def test_public_surface_is_declared():
    """__all__ is the whole package surface, not just a star-import filter.

    maturin's generated __init__ copies __all__ verbatim after a star import,
    so a name missing here is missing from the package: dropping __version__
    from this list deleted vanedb.__version__ outright.
    """
    assert set(vanedb.__all__) == {
        "Metric",
        "FlatIndex",
        "ApproxIndex",
        "SearchResults",
        "DiskIndex",
        "DiskIndexBuilder",
        "VaneError",
        "DimensionMismatchError",
        "BatchLengthMismatchError",
        "ZeroDimensionError",
        "NotFoundError",
        "DuplicateIdError",
        "InvalidKError",
        "NonFiniteValueError",
        "InvalidParameterError",
        "MissingFileError",
        "CorruptError",
        "IoError",
        "BackendError",
        "__version__",
    }
    for name in vanedb.__all__:
        assert hasattr(vanedb, name), f"{name} is exported but missing"


# --- DiskIndex ---


def test_disk_store_round_trip(tmp_path):
    """The memory-mapped store must be reachable from Python at all (#84)."""
    path = str(tmp_path / "store.vndb")
    builder = vanedb.DiskIndexBuilder(3, vanedb.Metric.L2)
    for i in range(20):
        builder.add(i, [float(i), 1.0, 2.0])
    assert len(builder) == 20
    assert builder.dimension == 3
    builder.save(path)

    store = vanedb.DiskIndex.open(path)
    assert len(store) == store.size() == 20
    assert store.dimension == 3
    assert store.contains(7)
    assert not store.contains(999)
    assert store.get(7) == [7.0, 1.0, 2.0]
    hits = store.search([7.0, 1.0, 2.0], 1)
    assert hits[0][0] == 7


def test_disk_store_rejects_a_bad_file(tmp_path):
    path = tmp_path / "not-a-store.vndb"
    path.write_bytes(b"nonsense" * 8)
    with pytest.raises(ValueError):
        vanedb.DiskIndex.open(str(path))


def test_disk_store_is_in_the_public_surface():
    assert "DiskIndex" in vanedb.__all__
    assert "DiskIndexBuilder" in vanedb.__all__


def test_approx_index_delete():
    """Deletion is what the release was waiting on (#91)."""
    idx = vanedb.ApproxIndex(2, capacity=64)
    for i in range(40):
        idx.add(i, [float(i), 0.0])
    assert len(idx) == 40

    idx.remove(7)
    assert len(idx) == 39
    assert not idx.contains(7)
    assert all(hit[0] != 7 for hit in idx.search([7.0, 0.0], 5))

    with pytest.raises(ValueError):
        idx.remove(7)

    # The id is free again.
    idx.add(7, [700.0, 0.0])
    assert len(idx) == 40
    assert idx.search([700.0, 0.0], 1)[0][0] == 7


def test_upsert_and_compaction():
    """Tombstones accumulate; compact() reclaims them (#91)."""
    idx = vanedb.ApproxIndex(2, capacity=8)
    idx.add(1, [1.0, 0.0])
    for i in range(200):
        idx.upsert(1, [float(i), 0.0])
    assert len(idx) == 1
    assert idx.tombstones == 200

    idx.compact()
    assert idx.tombstones == 0
    assert len(idx) == 1
    assert idx.search([199.0, 0.0], 1)[0][0] == 1


@pytest.mark.parametrize(
    "metric", [vanedb.Metric.L2, vanedb.Metric.COSINE, vanedb.Metric.DOT]
)
def test_every_metric_round_trips_and_is_reportable(metric, tmp_path):
    """DOT had no binding-level coverage at all, and no class reported its metric.

    A loaded index reads its metric out of the file, so without a getter the
    caller cannot check that their query convention matches what was stored.
    """
    vecs = [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]]

    store = vanedb.FlatIndex(2, metric)
    for i, v in enumerate(vecs):
        store.add(i, v)
    assert store.metric == metric
    assert len(store.search([1.0, 0.0], 3)) == 3

    index = vanedb.ApproxIndex(2, metric)
    for i, v in enumerate(vecs):
        index.add(i, v)
    assert index.metric == metric
    path = tmp_path / f"i-{metric}.hnsw"
    index.save(str(path))
    assert vanedb.ApproxIndex.load(str(path)).metric == metric

    builder = vanedb.DiskIndexBuilder(2, metric)
    for i, v in enumerate(vecs):
        builder.add(i, v)
    disk_path = tmp_path / f"d-{metric}.vndb"
    builder.save(str(disk_path))
    assert vanedb.DiskIndex.open(str(disk_path)).metric == metric


def test_dot_ranks_by_largest_inner_product():
    """Dot is not a metric: the longest aligned vector wins, not the closest."""
    index = vanedb.FlatIndex(2, vanedb.Metric.DOT)
    index.add(1, [1.0, 0.0])
    index.add(2, [4.0, 0.0])
    index.add(3, [0.0, 1.0])
    ids = [i for i, _ in index.search([1.0, 0.0], 3)]
    assert ids[0] == 2, "Dot must rank the largest inner product first"
    assert ids[-1] == 3


# --- Paths ---


def test_every_path_argument_accepts_os_pathlike(tmp_path):
    """`pathlib.Path` is how modern Python spells a path.

    Every path argument took `&str`, so `index.save(Path(...))` raised
    `TypeError: 'PosixPath' object is not an instance of 'str'` — and the
    guide's own example had to wrap the path in `str()` to work. The four
    entry points now take `PathBuf`, which PyO3 fills from `str` or anything
    implementing `os.fspath`.
    """
    graph = tmp_path / "graph.vndb"
    index = vanedb.ApproxIndex(2, vanedb.Metric.L2)
    index.add_batch([1, 2], [[1.0, 0.0], [0.0, 1.0]])
    index.save(graph)
    assert graph.is_file()
    assert len(vanedb.ApproxIndex.load(graph)) == 2

    corpus = tmp_path / "corpus.vndb"
    builder = vanedb.DiskIndexBuilder(2, vanedb.Metric.L2)
    builder.add(1, [1.0, 0.0])
    builder.save(corpus)
    assert len(vanedb.DiskIndex.open(corpus)) == 1


def test_paths_accept_any_fspath_object(tmp_path):
    """Not only `pathlib.Path`: the protocol is `os.fspath`, so a caller's own
    path-like wrapper works too."""

    class Wrapper:
        def __init__(self, path):
            self._path = path

        def __fspath__(self):
            return str(self._path)

    graph = tmp_path / "graph.vndb"
    index = vanedb.ApproxIndex(2, vanedb.Metric.L2)
    index.add(1, [1.0, 0.0])
    index.save(Wrapper(graph))
    assert len(vanedb.ApproxIndex.load(Wrapper(graph))) == 1


def test_a_path_that_is_not_a_path_is_a_typeerror(tmp_path):
    """A non-path stays a `TypeError`; accepting `os.PathLike` must not make
    every object a path."""
    index = vanedb.ApproxIndex(2, vanedb.Metric.L2)
    with pytest.raises(TypeError):
        index.save(42)
    with pytest.raises(TypeError):
        vanedb.ApproxIndex.load(42)


def test_a_missing_pathlib_path_still_raises_filenotfounderror(tmp_path):
    """The exception mapping must not depend on how the path was spelled."""
    with pytest.raises(FileNotFoundError):
        vanedb.ApproxIndex.load(tmp_path / "absent.vndb")
    with pytest.raises(FileNotFoundError):
        vanedb.DiskIndex.open(tmp_path / "absent.vndb")


@pytest.mark.parametrize("index_type", [vanedb.FlatIndex, vanedb.ApproxIndex])
def test_batch_id_conversion_preserves_the_first_error(index_type):
    class FailingId:
        calls = 0

        def __index__(self):
            self.calls += 1
            if self.calls == 1:
                raise ValueError("id conversion failed")
            return 42

    index = index_type(1, vanedb.Metric.L2)
    value = FailingId()
    with pytest.raises(ValueError, match="id conversion failed"):
        index.add_batch([value], [[1.0]])
    assert value.calls == 1
    assert len(index) == 0


def test_classes_report_their_module():
    """Exported types identify their importable module in introspection and repr."""
    for cls in (
        vanedb.Metric,
        vanedb.FlatIndex,
        vanedb.ApproxIndex,
        vanedb.DiskIndex,
        vanedb.DiskIndexBuilder,
    ):
        assert cls.__module__ == "vanedb", f"{cls.__name__} says {cls.__module__}"
        if isinstance(cls, enum.EnumMeta):
            # `EnumType.__repr__` is `<enum 'Metric'>` and names no module;
            # the importable name is what pickle and introspection use.
            assert f"{cls.__module__}.{cls.__qualname__}" == "vanedb.Metric"
            continue
        assert "vanedb." in repr(cls), repr(cls)

    index = vanedb.FlatIndex(2, vanedb.Metric.L2)
    assert repr(index).startswith("<vanedb.FlatIndex"), repr(index)


def test_metric_survives_a_pickle_round_trip():
    """`Metric` must cross a process boundary; the index types must not pretend to.

    A worker pool pickles its arguments, so a metric that cannot be pickled
    fails at the boundary rather than in the code that chose it. Protocols 0
    and 1 pickle a class by name, which is what naming the module fixed -- and
    fixing it moved the failure rather than removing it: `dumps` began
    succeeding, emitting a blob that recorded no variant at all, and only
    `loads` failed. That is the worse of the two failures, because by then the
    bytes have been written somewhere.
    """
    # Enumerated, not listed: a fourth variant must be covered without a
    # hand-written tuple here. `Metric` is an `enum.IntEnum`, so it iterates.
    metrics = list(vanedb.Metric)
    assert len(metrics) == 3, f"expected three metrics, found {metrics}"
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        for metric in metrics:
            restored = pickle.loads(pickle.dumps(metric, protocol=protocol))
            # The variants are singletons, so identity is the real contract:
            # equality alone would pass for a blob that lost the variant and
            # rebuilt L2, which is exactly the bug that shipped the empty blob.
            assert restored is metric, f"protocol {protocol} lost {metric!r}"
    for metric in metrics:
        assert copy.deepcopy(metric) is metric
        assert copy.copy(metric) is metric


def test_indexes_refuse_to_pickle_at_dump_time():
    """An index holds vectors that belong in a `.vndb` file, not in a pickle.

    This was already true before `Metric` gained `__reduce__`, so it closes no
    gap -- it is a tripwire, and `Metric` is why one is worth having. Naming
    that type's module made protocols 0 and 1 start *succeeding*, handing back
    bytes no `loads` would accept. Anything that later gives these types a
    reduce path, or state PyO3 can pickle for them, has to be deliberate.
    """
    index = vanedb.FlatIndex(2, vanedb.Metric.L2)
    approx = vanedb.ApproxIndex(2, vanedb.Metric.L2)
    for obj in (index, approx):
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            with pytest.raises(TypeError):
                pickle.dumps(obj, protocol=protocol)


def test_metric_works_as_a_dict_key():
    """`#[pyclass(eq)]` sets `__hash__ = None`, which bars the obvious uses.

    A metric is the natural key for a dict of per-metric indexes or a cache,
    and `functools.lru_cache` on any function taking one needs it too. The hash
    has to agree with `eq_int`: `Metric.L2 == 0` is true, so the two must hash
    alike or a dict holding both contradicts `==`.
    """
    metrics = (vanedb.Metric.L2, vanedb.Metric.COSINE, vanedb.Metric.DOT)
    assert len(set(metrics)) == 3
    assert {vanedb.Metric.COSINE: "cos"}[vanedb.Metric.COSINE] == "cos"
    for value, metric in enumerate(metrics):
        assert hash(metric) == hash(value), f"{metric!r} must hash as {value}"


def test_filtered_search():
    store = vanedb.FlatIndex(2)
    approx = vanedb.ApproxIndex(2)
    for i in range(10):
        store.add(i, [float(i), float(i)])
        approx.add(i, [float(i), float(i)])

    q = [0.1, 0.1]
    # Allow
    res_store = store.search(q, 5, allow_ids=[2, 4, 6])
    assert [r[0] for r in res_store] == [2, 4, 6]
    res_approx = approx.search(q, 5, allow_ids=[2, 4, 6])
    assert [r[0] for r in res_approx] == [2, 4, 6]

    # Deny
    res_deny = store.search(q, 2, deny_ids=[0])
    assert res_deny[0][0] == 1
    res_deny_approx = approx.search(q, 2, deny_ids=[0])
    assert res_deny_approx[0][0] == 1

    # Predicate
    res_pred = store.search(q, 3, filter=lambda id: id % 2 == 1)
    assert [r[0] for r in res_pred] == [1, 3, 5]
    res_pred_approx = approx.search(q, 3, filter=lambda id: id % 2 == 1)
    assert [r[0] for r in res_pred_approx] == [1, 3, 5]

    # Mutually exclusive
    with pytest.raises(ValueError):
        store.search(q, 5, allow_ids=[1], deny_ids=[2])
    with pytest.raises(ValueError):
        store.search(q, 5, filter=lambda _: True, allow_ids=[1])

    # Validation errors on unsorted or duplicate lists
    with pytest.raises(ValueError, match="sorted in strictly ascending order"):
        store.search(q, 5, allow_ids=[5, 2])
    with pytest.raises(ValueError, match="sorted in strictly ascending order"):
        approx.search(q, 5, allow_ids=[2, 2, 5])
    with pytest.raises(ValueError, match="sorted in strictly ascending order"):
        store.search(q, 5, deny_ids=[5, 2])

    # Non-callable filter
    with pytest.raises(TypeError, match="callable"):
        store.search(q, 5, filter="not a function")

    # max_ef_search on approx
    res_widened = approx.search(q, 5, allow_ids=[2, 4], ef_search=10, max_ef_search=40)
    assert [r[0] for r in res_widened] == [2, 4]


