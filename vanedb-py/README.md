# VaneDB for Python

VaneDB is an embeddable vector database backed by Rust. Store vectors and search
for their nearest neighbors inside your Python process, without a database
server. Supply your own embeddings; VaneDB does not generate them. It stores only
`(id, vector)` pairs; keep your own metadata and id-to-document mapping
alongside it, and pass matching IDs or a predicate to restrict search results.

The `vanedb` package is the shipping Python implementation. C++ bindings are
kept in the repository for reference and local testing, and are not published.

If you do not yet have embeddings, the
[getting started guide](https://github.com/vanedb/vanedb/blob/main/docs/GETTING_STARTED.md)
sets up a provider (local Ollama, sentence-transformers, or OpenAI) and searches
text end to end.

## Installation

Requires Python 3.11 or newer.

```sh
python -m pip install vanedb
```

Python lists work without additional dependencies. NumPy is optional; its arrays
can also be used for vector and batch inputs.

## Quick start

Use `FlatIndex` for exact search, or `ApproxIndex` for approximate search.
Both return `(id, distance)` pairs, with the nearest results first.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from vanedb import Metric, ApproxIndex, FlatIndex

ids = [101, 202]
vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
query = [1.0, 0.0, 0.0]

# Exact cosine-distance search.
store = FlatIndex(3, Metric.COSINE)
store.add_batch(ids, vectors)
assert store.search(query, 1) == [(101, 0.0)]

# Approximate search; capacity is a reserve hint and the index can grow.
index = ApproxIndex(3, Metric.COSINE, capacity=100, seed=42)
index.add_batch(ids, vectors)
index.ef_search = 100
hits = index.search(query, 1)
assert hits == [(101, 0.0)]

# Save and reload the index without rebuilding it.
with TemporaryDirectory() as directory:
    path = Path(directory) / "index.bin"
    index.save(path)
    restored = ApproxIndex.load(path)
    assert restored.search(query, 1) == hits
    assert ApproxIndex.from_bytes(index.to_bytes()).search(query, 1) == hits
```

Every path argument — `ApproxIndex.save`/`load`, `DiskIndexBuilder.save` and
`DiskIndex.open` — takes a `str` or any `os.PathLike`, so a `pathlib.Path`
needs no `str()` around it.

Supported metrics are `Metric.L2` (squared Euclidean distance),
`Metric.COSINE`, and `Metric.DOT` (negative dot product). `Metric` is an
`enum.IntEnum`, so `.name`, `.value`, `list(Metric)` and `Metric(1)` work as
for any Python enum, and its values are the ones a `.vndb` file stores.
For each metric, smaller distances rank first. Vectors must match the store or
index dimension and contain finite values; IDs must be unique unsigned 64-bit
integers.

`len(index)` is the count on every index type and truth testing says whether
it is empty; `size()` is kept as an alias for readers coming from C++ or
JavaScript. `get` and `get_vector` return the stored vector, or `None` when
nothing is stored under the id, so a lookup miss is a value rather than an
exception; `contains` is the cheaper probe when the vector is not needed.

Exceptions are chosen so a caller can branch on the type rather than parse the
message. Every failure the engine reports is a subclass of `vanedb.VaneError`
and of the built-in it always was, so `except ValueError` keeps working and
`except vanedb.VaneError` catches everything the engine raises:

| Class | Also a | Raised by |
|---|---|---|
| `DimensionMismatchError` | `ValueError` | a vector or query of the wrong length |
| `BatchLengthMismatchError` | `ValueError` | a batch whose ids and rows disagree |
| `ZeroDimensionError` | `ValueError` | a constructor given dimension 0 |
| `NotFoundError` | `ValueError` | `remove` of an id that is not stored |
| `DuplicateIdError` | `ValueError` | `add` of an id that is already stored |
| `InvalidKError` | `ValueError` | `search` with `k = 0` |
| `NonFiniteValueError` | `ValueError` | a NaN or infinity in a vector or query |
| `InvalidParameterError` | `ValueError` | an out-of-range parameter, an unsorted id list, conflicting filters |
| `MissingFileError` | `FileNotFoundError` | `load` or `open` of an absent file |
| `CorruptError` | `ValueError` | a file or bytes that are not a vanedb structure |
| `IoError` | `OSError` | any other I/O failure |
| `BackendError` | `RuntimeError` | an unavailable compute backend (none exposed today) |

So "load it, or build it if absent" needs no message matching. Errors the
binding raises before an argument reaches the engine keep the plain built-in:
a negative or out-of-range integer is `ValueError`, a wrong type `TypeError`,
and a predicate calling back into the index being searched `RuntimeError`.
`add_batch` checks the shape of its input the same way, so a row of the wrong
length, or ids and rows that disagree in number, is a plain `ValueError`
there and not one of the classes above.

`ApproxIndex.search` accepts a keyword-only `ef_search` that applies to that
query alone, leaving the shared `ef_search` property untouched — searches
release the GIL, so raising recall by assigning to the property is visible to
concurrent threads. `m`, `ef_construction` and `seed` are readable on any `ApproxIndex`,
including one from `ApproxIndex.load`, whose graph the caller did not build.
`get` and `get_vector` are the same operation on every index type, so swapping
`FlatIndex` for `ApproxIndex` does not mean renaming call sites.

## Filtered search

All three index types accept one of `allow_ids`, `deny_ids`, or `filter`:

```python
from vanedb import ApproxIndex, FlatIndex

query = [1.0, 0.0, 0.0]
store = FlatIndex(3)
index = ApproxIndex(3)
for database in (store, index):
    database.add_batch([101, 202], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
store.search(query, 10, allow_ids=[101, 202])
store.search(query, 10, deny_ids=[202])
allowed = {101, 202}  # Metadata belongs to your application.
store.search(query, 10, filter=lambda id: id in allowed)
index.search(query, 10, allow_ids=[101, 202], ef_search=50, max_ef_search=200)
```

ID lists must be sorted, unique unsigned 64-bit integers; NumPy `uint64`
arrays work too. An empty allow list matches nothing; an empty deny list
matches everything. Combining filters raises `ValueError`.

Lists are the fast path: a Python predicate re-acquires the GIL for every
candidate, while the surrounding search releases it. Predicates must be
synchronous and stable for the duration of a query; they may be called more
than once for an ID. They run while the index holds a read lock, so they must
not call methods on that same index, modify it, or wait for another thread to
modify it; a direct call from the predicate raises `RuntimeError` ("a filter
predicate must not call methods on the index being searched") rather than
deadlocking. They can consult external metadata or search another index.
Callback exceptions, including failures converting the result to `bool`,
propagate from `search` without returning partial results.

Exact indexes return the nearest matching vectors. Approximate search keeps
excluded nodes available for graph traversal and can return fewer than `k`
matches. `max_ef_search` limits beam widening, defaulting to four times the
effective initial beam; it does not impose a hard limit on nodes visited.
As a rule of thumb, set `ef_search` on the order of `k` divided by the
fraction of ids the filter accepts, and leave `max_ef_search` at its default
of four times the beam, or raise it if results still fall short of `k`;
raising only the cap does not improve results that already fill `k`. In one
20,000-vector L2 experiment at 0.2% selectivity and `k = 10`, the defaults
under-filled 180 of 200 queries. This is workload-specific, not a universal
threshold. `ApproxIndex.search` returns `SearchResults`, a `list` with a
`beam_capped` attribute: it is true when a filtered result is shorter than
`k` and the filter matches more live ids than were returned. Raise
`ef_search` or `max_ef_search` in that case (#304).
Measured recall at
several selectivities is in
[the 0.2.0 validation record](https://github.com/vanedb/vanedb/blob/main/docs/release/0.2.0-filtered-search-validation.md#recall-on-real-embeddings).

`ApproxIndex` writes shared VNDB v2 graph files. Both engines preserve their
vectors, links, IDs and deleted slots; further insertions may differ across
engines. Legacy Rust graphs remain readable: load and save to a new path to
migrate. Older readers cannot open VNDB v2. Keep originals and source vectors
while verifying migration. During 0.x, APIs and persistence formats may change in a minor release.
Existing format identifiers will not be reinterpreted; new encodings require
new identifiers and readers for existing files are retained. Older readers
need not accept future formats. Future insertions need not reproduce identical topology. `DiskIndex`
continues to use shared VNDB v1 files. Disk construction buffers vectors in
memory before saving, while the opened index uses a read-only memory mapping.

`DiskIndexBuilder` is the only way to create a file `DiskIndex.open` accepts:

```python
from vanedb import DiskIndex, DiskIndexBuilder, Metric

builder = DiskIndexBuilder(3, Metric.L2)
builder.add(1, [1.0, 0.0, 0.0])
builder.add(2, [0.0, 1.0, 0.0])
builder.save("corpus.vndb")

index = DiskIndex.open("corpus.vndb")
print(len(index))                        # 2
print(index.search([0.9, 0.1, 0.0], 1))  # [(1, ...)]
```

`DiskIndex` has no constructor of its own — `DiskIndex(...)` raises `TypeError`.

For `DiskIndex.open(path)`, keep the underlying file immutable from before the
call until the last reference to the index is released. Prevent every process
from writing or truncating that file, including through other paths or open
handles. A read-only mapping does not prevent those changes; they can corrupt
results or crash Python. To update the data, write a separate file and atomically
replace the path where supported. Existing indexes keep the original mapping;
open a new index to read the replacement.

The C++ Python package has different constructor keywords and returns separate
id and distance arrays. Changing engines requires adapting those calls and
checking feature availability, in addition to changing the import.

## Project

- [Source code and examples](https://github.com/vanedb/vanedb)
- [Issues](https://github.com/vanedb/vanedb/issues)
- [MIT license](https://github.com/vanedb/vanedb/blob/main/LICENSE)
