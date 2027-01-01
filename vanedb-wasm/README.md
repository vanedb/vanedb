# VaneDB for JavaScript

Vector search in Node.js and the browser, using the Rust engine compiled to
WebAssembly. Bring your own embeddings.

```sh
npm install @vanedb/wasm
```

One package serves both runtimes through conditional `exports`, so the same
source works either way.

```js
import init, { ApproxIndex } from '@vanedb/wasm';

await init();          // no-op under Node, loads the module in a browser

const index = new ApproxIndex(3, 'cosine', 100, 16, 200);
index.add(101n, new Float32Array([1, 0, 0]));

const hits = index.search(new Float32Array([1, 0, 0]), 1);
console.log(hits.ids[0], hits.distances[0]);   // 101n, 0

hits.free();
index.free();
```

`require('@vanedb/wasm')` works too. Browser bundlers can resolve the same
import using the package's browser export. For a page without a bundler,
serve the project over HTTP and use the installed module's relative URL:

```html
<script type="module">
  import init, { FlatIndex } from './node_modules/@vanedb/wasm/web/index.js';
  await init();
  const index = new FlatIndex(3, 'cosine');
  index.add(101n, new Float32Array([1, 0, 0]));
  const hits = index.search(new Float32Array([1, 0, 0]), 1);
  console.log(hits.ids[0]); // 101n
  hits.free();
  index.free();
</script>
```

Keep the `web/` directory's JavaScript and `.wasm` files together so `init()`
can fetch the module. Browsers cannot resolve bare npm names without a bundler
or an import map.

## Persistence

`ApproxIndex.toBytes()` returns a `Uint8Array` that is a VNDB file — a copy
out of WebAssembly memory, the same bytes `save` would write on disk in Rust
or Python. `ApproxIndex.fromBytes(bytes)` reads one; `bytes` is a `Uint8Array` or
`ArrayBuffer`. Compact first if tombstones should not be stored; the length
equals the file size. `FlatIndex` stays in-memory only.

The JavaScript package then hangs `save(name)` / `load(name)` on `ApproxIndex`
over a small `Storage` adapter. IndexedDB is the browser default; the
filesystem is the Node default. `name` is a single path segment (`corpus`,
not `data/corpus`) so the same call works in both. `load` of an unknown
name resolves to `null`.
Without a bundler, import from `./node_modules/@vanedb/wasm/web/index.js`
as in the sample above; with a bundler or in Node, the bare specifier works.

Browser:

```js
import init, { ApproxIndex } from '@vanedb/wasm';

await init();
const index = new ApproxIndex(3, 'cosine', 100, 16, 200);
index.add(101n, new Float32Array([1, 0, 0]));
await index.save('corpus');
index.free();

// Later, including after a page reload:
const loaded = await ApproxIndex.load('corpus');
console.log(loaded.size()); // 1
loaded.free();
```

Node, the same calls, writing `corpus` as a file in the working directory:

```js
import init, { ApproxIndex } from '@vanedb/wasm';

await init();
const index = new ApproxIndex(3, 'cosine', 100, 16, 200);
index.add(101n, new Float32Array([1, 0, 0]));
await index.save('corpus');
index.free();

const loaded = await ApproxIndex.load('corpus');
console.log(loaded.size()); // 1
loaded.free();
```

Pass `{ put, get, delete }` as a second argument to use another store, or
construct `indexedDbStorage(dbName?)` / `fileStorage(directory?)` explicitly.
Bytes saved in a browser load in Rust, Python and C, and the reverse.

The 0.2.0 WebAssembly module is about 91 KB gzipped (249 KB unpacked), and the
JavaScript in the package, both the Node and the browser build, about 16 KB
gzipped (84 KB unpacked). CI prints the exact figures from
`scripts/check_npm_package.py` on every build.

## Indexes

`new ApproxIndex(dimension, metric, capacity, m, ef_construction, seed?)` —
approximate search over an HNSW graph. Capacity is a reserve hint, not a limit:
the index grows past it. `m` and `ef_construction` control graph construction.
`seed` defaults to 42 and fixes the topology for a given insertion order. Read
them back with `m()`, `ef_construction()`, `capacity()` and `seed()`. Set
the `index.efSearch` property to trade search speed for recall.

`new FlatIndex(dimension, metric)` — exact search with the shared methods below.

Both provide `add`, `add_batch`, `search`, `get`, `get_vector`, `remove`,
`contains`, `size()`, `metric()` and `dimension()`. Both spellings of the read
exist so a program is not tied to one index type; they return the vector as a
`Float32Array`, or `undefined` when nothing is stored under the id, so a
lookup miss is a value rather than an exception. `size()` is the count, as
on a `Map`, and `size() === 0` the emptiness test. The module also exports
`version()`.

## Filtered search

Both indexes accept an optional search-options object in the third argument:

```js
const query = new Float32Array([1, 0, 0]);
const hits = index.search(query, 10, {
  allow: new BigUint64Array([101n, 202n]),
  efSearch: 50,       // ApproxIndex only
  maxEfSearch: 200,   // ApproxIndex only
});
hits.free();
```

Use exactly one of `allow`, `deny`, or `predicate`. Lists must be sorted and
unique. They accept `BigUint64Array` or arrays of unsigned 64-bit BigInts;
ordinary Number IDs also work through `Number.MAX_SAFE_INTEGER`. An empty
allow list matches nothing; an empty deny list matches everything. Conflicting
filters and malformed lists throw an error.

A predicate takes a BigInt ID, for example `{ predicate: id => allowed.has(id) }`
with an application-owned metadata set. Lists are faster because predicates
cross the JavaScript/WebAssembly boundary for each candidate. Predicates must
be synchronous and stable during the query; an ID may be checked more than
once. A thenable or generator result throws `TypeError` instead of matching
the candidate. They run while the index is locked for reading: do not call
methods on the same index, modify or free it, or wait for another task to
modify it. A
direct call from the predicate throws an `Error` whose `code` is
`"ERR_REENTRANT_SEARCH"` rather than hanging the page. Searching another
index is supported. A callback exception propagates from
`search`, preserving the original thrown value and discarding partial results.

The existing `ApproxIndex.search(query, k, efSearch)` numeric argument remains
supported. The options object's `efSearch` and `maxEfSearch` apply to that
query alone. Approximate filtering can return fewer than `k` matches;
`maxEfSearch` caps beam widening, by default at four times the initial beam,
and does not impose a hard limit on nodes visited.
As a rule of thumb, set `efSearch` on the order of `k` divided by the
fraction of ids the filter accepts, and leave `maxEfSearch` at its default
of four times the beam, or raise it if results still fall short of `k`;
raising only the cap does not improve results that already fill `k`.
Measured recall at
several selectivities is in
[the 0.2.0 validation record](https://github.com/vanedb/vanedb/blob/main/docs/release/0.2.0-filtered-search-validation.md#recall-on-real-embeddings).

## Deleting

On `ApproxIndex`, `remove(id)` tombstones a vector: it stops appearing in results immediately but
keeps its graph links, which may be the only route between live
neighbourhoods. `tombstones()` counts what that has cost and `compact()`
reclaims it — worth calling once churn accumulates, since a browser is the most
memory-constrained runtime this package targets.
`FlatIndex.remove(id)` removes the entry immediately and makes its slot reusable;
allocated memory can remain reserved. It has no tombstones or `compact()` method.

`ApproxIndex.upsert(id, vector)` replaces a vector in one operation, inserting
it if the id is absent. It is not `remove` then `add`: those can fail between
the halves and leave the id deleted, and invalid input here leaves the existing
vector unchanged. Each replaced slot becomes a tombstone, so repeated
replacements grow storage until `compact()`.

`ApproxIndex.search` takes an optional beam width — `search(query, k, 64)` —
that applies to that query alone and leaves `index.efSearch` untouched. Use it
to spend extra recall on one hard query without paying for it on every later
one. A width below `k` is raised to `k`, so `0` is the narrowest legal override
rather than a request to use the index's setting — omit the argument for that.
Measure recall and latency on your own data when choosing one.

Neither exists on `FlatIndex`, which is exact and has no beam. Its third
argument is the filter options object, so `flatIndex.search(query, k, 64)`
throws rather than accepting a width it would ignore.

## Values

Metrics are strings: `"l2"` is squared Euclidean distance, `"cosine"` is cosine
distance, `"dot"` is negative dot product. Lower distances rank first.

Single IDs are unsigned 64-bit `bigint`, or a `number` that is a nonnegative
safe integer (through `Number.MAX_SAFE_INTEGER`), the same rule as the filter
ID lists; batch IDs are a `BigUint64Array`.
JavaScript typed arrays wrap out-of-range values when constructed, so validate
IDs before putting them in a batch array. Vectors are finite `Float32Array`
values matching the index dimension; batch vectors are flattened in row order.
A plain array of numbers, or another numeric typed array, is converted; an
element that is not a number (`null`, `undefined`, a hole, a string, a
boolean) throws rather than becoming `0` or `1`. Numeric parameters such as
`k`, `dimension` and `efSearch` must be JavaScript numbers: `null`, strings
and objects are rejected before any coercion, never read as `0`. Invalid
inputs throw.

## Errors

Every failure the engine reports is thrown as an `Error` whose `message` is
the engine's own text and whose `code` mirrors the C ABI's status name, so a
caller can branch without matching the message:

| `code` | Thrown by |
|---|---|
| `ERR_DIMENSION_MISMATCH` | a vector or query of the wrong length |
| `ERR_BATCH_LENGTH_MISMATCH` | a batch whose ids and rows disagree |
| `ERR_ZERO_DIMENSION` | a constructor given dimension 0 |
| `ERR_NOT_FOUND` | `remove` of an id that is not stored (`get` returns `undefined`) |
| `ERR_DUPLICATE_ID` | `add` of an id that is already stored |
| `ERR_INVALID_K` | `search` with `k = 0` |
| `ERR_NON_FINITE_VALUE` | a NaN or infinity in a vector or query |
| `ERR_INVALID_PARAMETER` | an out-of-range parameter, an unsorted id list, conflicting filters |
| `ERR_CORRUPT` | `fromBytes` or `load` of bytes that are not a vanedb graph |
| `ERR_FILE_NOT_FOUND`, `ERR_IO`, `ERR_BACKEND`, `ERR_UNKNOWN` | reserved for the matching engine failures |
| `ERR_REENTRANT_SEARCH` | a predicate calling back into the index being searched |

The declarations export the union as `VaneErrorCode`. An argument the
binding rejects before it reaches the engine (a wrong type, a `null`, an
out-of-range number or id) throws an `Error` with a message and no `code`.

`search` returns a `SearchResults` whose `ids` and `distances` share positions.
`beamCapped` is true when a filtered graph search returned fewer than `k`
hits and the filter matches more live ids than were returned; raise `efSearch`
or `maxEfSearch` in that case.
Copy what you need, then call `free()` on the result and the index to release
WebAssembly memory.

## Building from source

See the [repository](https://github.com/vanedb/vanedb/tree/main/vanedb-wasm).
