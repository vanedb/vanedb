"""The stub must match the runtime module.

A stub that disagrees with the runtime is worse than no stub: the editor
confidently autocompletes a method that does not exist.
"""

import ast
import enum
import inspect
import pathlib

import vanedb

# Resolved through the imported package, not the repo layout: CI copies this
# suite outside the tree to test the built wheel, and the stub that ships is
# the one worth checking anyway.
STUB = pathlib.Path(vanedb.__file__).resolve().parent / "__init__.pyi"


def _stub_tree() -> ast.Module:
    return ast.parse(STUB.read_text(encoding="utf-8"))


def _stub_classes() -> dict[str, set[str]]:
    """Class name -> the members the stub declares for it."""
    classes = {}
    for node in _stub_tree().body:
        if isinstance(node, ast.ClassDef):
            members = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    members.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    members.add(item.target.id)
                elif isinstance(item, ast.Assign):
                    # Enum members are plain assignments: `L2 = 0`.
                    members.update(t.id for t in item.targets if isinstance(t, ast.Name))
            classes[node.name] = members
    return classes


def _runtime_members(obj: type) -> set[str]:
    if issubclass(obj, BaseException):
        # An exception class declares no members of its own; `args`,
        # `add_note` and OSError's `errno` come from the built-in base the
        # stub names, and are the built-in's to declare.
        return set()
    if issubclass(obj, enum.Enum):
        # `dir()` on an IntEnum lists every int method; the members are the
        # surface the stub declares.
        return set(obj.__members__)
    names = set(dir(obj))
    if issubclass(obj, list):
        # `SearchResults` is a list; `append`, `sort` and the rest are the
        # built-in's to declare, and the stub names it as the base.
        names -= set(dir(list))
    return {
        name
        for name in names
        if not name.startswith("_") or name in {"__len__", "__init__"}
    }


def test_the_stub_and_marker_ship_in_the_package():
    assert STUB.is_file(), f"no __init__.pyi in {STUB.parent}"
    assert (STUB.parent / "py.typed").is_file(), f"no py.typed in {STUB.parent}"


def test_the_stub_declares_every_exported_name():
    stubbed = set(_stub_classes()) | {
        node.target.id
        for node in _stub_tree().body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    for name in vanedb.__all__:
        assert name in stubbed, f"{name} is exported but missing from the stub"


def test_no_stubbed_class_is_missing_a_runtime_member():
    for cls_name, stubbed in _stub_classes().items():
        runtime = getattr(vanedb, cls_name, None)
        if runtime is None:
            continue
        missing = _runtime_members(runtime) - stubbed
        # DiskIndex has no constructor; __init__ is inherited from object.
        missing.discard("__init__")
        assert not missing, f"{cls_name} gained {sorted(missing)}; the stub is stale"


def test_no_stubbed_member_has_disappeared_from_the_runtime():
    for cls_name, stubbed in _stub_classes().items():
        runtime = getattr(vanedb, cls_name, None)
        assert runtime is not None, f"stub declares {cls_name}, which does not exist"
        extra = {m for m in stubbed if not hasattr(runtime, m)}
        assert not extra, f"{cls_name} stub declares {sorted(extra)}, which the runtime lacks"


def test_stub_properties_match_runtime_descriptors():
    for cls in _stub_tree().body:
        if not isinstance(cls, ast.ClassDef):
            continue
        runtime = getattr(vanedb, cls.name)
        for member in cls.body:
            if not isinstance(member, ast.FunctionDef):
                continue
            if any(isinstance(d, ast.Attribute) and d.attr == "setter"
                   for d in member.decorator_list):
                continue
            properties = sum(isinstance(d, ast.Name) and d.id == "property"
                             for d in member.decorator_list)
            descriptor = inspect.isdatadescriptor(getattr(runtime, member.name))
            assert properties == int(descriptor), (
                f"{cls.name}.{member.name}: stub has {properties} property decorators; "
                f"runtime data descriptor={descriptor}"
            )


def test_read_only_scalar_accessors_are_properties():
    """`ix.tombstones` returned a bound method, printing
    `<built-in method tombstones ...>` where a count was expected.

    Nothing caught it. The stub agreed with the runtime — both said "method" —
    so the stub tests passed, and no functional test ever read the attribute
    without calling it. It only showed up when someone exercised the API by
    hand.

    `size` is deliberately excluded: it mirrors C++ `size()` for cross-engine
    parity (#85) and pairs with `__len__`. Every other read-only scalar is a
    property, and a Python caller who writes `ix.capacity` next to
    `ix.tombstones` should get a number from both.
    """
    import inspect

    expected = {
        "FlatIndex": ["dimension", "metric"],
        "ApproxIndex": ["dimension", "metric", "capacity", "ef_search", "tombstones"],
        "DiskIndex": ["dimension", "metric"],
        "DiskIndexBuilder": ["dimension"],
    }
    for cls_name, accessors in expected.items():
        cls = getattr(vanedb, cls_name)
        for name in accessors:
            attr = getattr(cls, name, None)
            assert attr is not None, f"{cls_name}.{name} is missing"
            assert inspect.isdatadescriptor(attr), (
                f"{cls_name}.{name} is a method; every read-only scalar accessor "
                f"except size() is a property, and a caller reading it without "
                f"parentheses gets a method object rather than an error"
            )


def test_stub_search_keywords_match_runtime_signatures():
    """The member-name checks above cannot see a keyword that the stub spells
    differently from the runtime, or one the stub declares and the runtime
    rejects. PyO3 publishes a text signature for every method declared with
    `#[pyo3(signature = ...)]`, so compare parameter names and kinds directly.
    """
    checked = 0
    for cls in _stub_tree().body:
        if not isinstance(cls, ast.ClassDef):
            continue
        runtime = getattr(vanedb, cls.name)
        for member in cls.body:
            if not isinstance(member, ast.FunctionDef) or member.name != "search":
                continue
            stub_args = member.args
            stub = [(a.arg, "positional") for a in stub_args.args if a.arg != "self"]
            stub += [(a.arg, "keyword") for a in stub_args.kwonlyargs]
            signature = inspect.signature(getattr(runtime, member.name))
            runtime_params = [
                (name, "keyword" if p.kind is p.KEYWORD_ONLY else "positional")
                for name, p in signature.parameters.items()
                if name != "self"
            ]
            assert stub == runtime_params, (
                f"{cls.name}.search: stub declares {stub}, runtime has {runtime_params}"
            )
            checked += 1
    assert checked == 3, "FlatIndex, ApproxIndex and DiskIndex each declare search"


def test_search_accepts_every_stubbed_keyword(tmp_path):
    """Belt and braces for the signature comparison: each keyword the stub
    declares is accepted by a real call on a tiny index of each class."""
    flat = vanedb.FlatIndex(1)
    flat.add(1, [0.])
    approx = vanedb.ApproxIndex(1)
    approx.add(1, [0.])
    builder = vanedb.DiskIndexBuilder(1)
    builder.add(1, [0.])
    path = str(tmp_path / "store.vndb")
    builder.save(path)
    disk = vanedb.DiskIndex.open(path)
    for index in (flat, approx, disk):
        assert index.search([0.], 1, filter=lambda _: True) == [(1, 0.)]
        assert index.search([0.], 1, allow_ids=[1]) == [(1, 0.)]
        assert index.search([0.], 1, deny_ids=[2]) == [(1, 0.)]
    assert approx.search([0.], 1, ef_search=4, max_ef_search=8) == [(1, 0.)]
