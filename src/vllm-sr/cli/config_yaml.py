"""YAML loading for Router config files that types token counts like the Router.

The Router decodes config.yaml with gopkg.in/yaml.v2 into an untyped map,
re-marshals it, and only then decodes the typed config, so a plain scalar
under ``routing.signals.context[].min_tokens`` or ``max_tokens`` reaches the
Router's ``TokenCount`` as yaml.v2's rendering of its implicit type (see
cli.goyaml_scalars). PyYAML applies its own implicit typing, which differs
from yaml.v2 for spellings such as ``1:30`` (a base-60 number to PyYAML, a
string to yaml.v2) or ``0o17`` and ``0X10`` (numbers to yaml.v2 only).
``vllm-sr config router`` forwards the original file, so validating PyYAML's
reading would accept a config the Router rejects or read one differently.

``safe_load_router_config`` composes the document with ``yaml.SafeLoader``
and, before construction, replaces each plain token-count scalar with the
text yaml.v2 would hand the Router. Quoted scalars are already literal on
both sides. If an alias shares a scalar with a normalized token count, the
Router schema determines where to retain its numeric or boolean type.

The same difference applies to every field the schema types as a number,
integer or boolean: ``1e-1`` is a string to PyYAML but 0.1 to yaml.v2, and
``1:22`` is 82 to PyYAML but a string the Router cannot decode into an
integer. Those plain scalars are retyped as yaml.v2 resolves them, so the CLI
accepts and rejects the same values as the Router. Fields typed as strings,
and fields that also accept a string, keep PyYAML's reading.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from copy import copy, deepcopy
from typing import IO, Any

import yaml
from jsonschema import Draft202012Validator

from cli.config_schema import schema_document
from cli.goyaml_scalars import router_scalar

TOKEN_COUNT_KEYS = frozenset({"min_tokens", "max_tokens"})

_STR_TAG = "tag:yaml.org,2002:str"
_NULL_TAG = "tag:yaml.org,2002:null"
_BINARY_TAG = "tag:yaml.org,2002:binary"
_NATIVE_TYPES = {
    "int": {"integer", "number"},
    "float": {"integer", "number"},
    "bool": {"boolean"},
}
_Schema = dict[str, Any]


def safe_load_router_config(stream: str | bytes | IO[str] | IO[bytes]) -> Any:
    """Load one YAML document like ``yaml.safe_load``, with context band
    token counts typed as the Router's decoder types them."""
    loader = yaml.SafeLoader(stream)
    try:
        node = loader.get_single_node()
        if node is None:
            return None
        node = type_numbers_like_router(node, loader)
        return loader.construct_document(type_token_counts_like_router(node, loader))
    finally:
        loader.dispose()


def type_token_counts_like_router(
    root: yaml.Node, loader: yaml.SafeLoader
) -> yaml.Node:
    """Normalize plain context band token counts and return the document node.

    A plain scalar becomes the string yaml.v2 would emit for its text, or
    null when yaml.v2 reads it as null. Quoted and block scalars, and scalars
    tagged ``!!str`` or ``!!binary``, are left alone: yaml.v2 does not type
    those either, and PyYAML already constructs them literally. Mappings and
    sequences are left for the schema to reject on both sides.
    """
    token_counts = {
        value_node
        for rule in _context_rule_nodes(root, loader)
        for key, value_node in _mapping_items(rule, loader)
        if key in TOKEN_COUNT_KEYS and _is_plain_typed_scalar(value_node, loader)
    }
    if not token_counts:
        return root

    scalars = {node: router_scalar(node.value) for node in token_counts}
    native = {
        node: (kind, text)
        for node, (kind, text) in scalars.items()
        if kind in _NATIVE_TYPES
    }
    if native:
        schema = schema_document()
        root = _preserve_scalar_aliases(
            root, (schema,), schema["$defs"], loader, native, set()
        )
    for value_node, (_, text) in scalars.items():
        value_node.tag = _NULL_TAG if text is None else _STR_TAG
        value_node.value = "" if text is None else text
    return root


def type_numbers_like_router(root: yaml.Node, loader: yaml.SafeLoader) -> yaml.Node:
    """Retype plain scalars in number, integer and boolean fields as yaml.v2 does.

    A field qualifies when the schema allows a number, integer or boolean
    there and does not also allow a string. Nulls keep PyYAML's reading, which
    matches yaml.v2's. Only the paths that change are copied, so an alias
    shared with a string field keeps its text.
    """
    schema = schema_document()
    return _type_numbers(root, (schema,), schema["$defs"], loader, set())


def _schema_types(variants: Iterable[_Schema]) -> set[str]:
    types: set[str] = set()
    for variant in variants:
        declared = variant.get("type")
        if isinstance(declared, str):
            types.add(declared)
        elif isinstance(declared, list):
            types.update(t for t in declared if isinstance(t, str))
    return types


def _type_numbers(
    node: yaml.Node,
    schemas: Iterable[_Schema | bool | None],
    definitions: dict[str, _Schema],
    loader: yaml.SafeLoader,
    ancestors: set[yaml.Node],
) -> yaml.Node:
    if node in ancestors:
        return node
    variants = tuple(
        variant
        for schema in schemas
        for variant in _schema_variants(node, schema, definitions, loader)
    )
    if not variants:
        return node
    if isinstance(node, yaml.ScalarNode):
        types = _schema_types(variants)
        if (
            not types & {"integer", "number", "boolean"}
            or "string" in types
            or not _is_plain_typed_scalar(node, loader)
        ):
            return node
        kind, text = router_scalar(node.value)
        if kind == "null":
            return node
        tag = f"tag:yaml.org,2002:{kind}" if kind in _NATIVE_TYPES else _STR_TAG
        if (node.tag, node.value) == (tag, text):
            return node
        typed = copy(node)
        typed.tag, typed.value = tag, text
        return typed

    ancestors.add(node)
    try:
        if isinstance(node, yaml.MappingNode):
            loader.flatten_mapping(node)
            children = []
            for key, value in node.value:
                fields = (
                    (
                        variant.get("properties", {}).get(
                            key.value, variant.get("additionalProperties")
                        )
                        for variant in variants
                    )
                    if isinstance(key, yaml.ScalarNode)
                    else ()
                )
                children.append(
                    (key, _type_numbers(value, fields, definitions, loader, ancestors))
                )
        else:
            items = tuple(variant.get("items") for variant in variants)
            children = [
                _type_numbers(item, items, definitions, loader, ancestors)
                for item in node.value
            ]
    finally:
        ancestors.remove(node)
    if children == node.value:
        return node
    result = copy(node)
    result.value = children
    return result


def _schema_variants(
    node: yaml.Node,
    schema: _Schema | bool | None,
    definitions: dict[str, _Schema],
    loader: yaml.SafeLoader,
) -> Iterator[_Schema]:
    if not isinstance(schema, dict):
        return
    if ref := schema.get("$ref"):
        yield from _schema_variants(
            node, definitions[ref.removeprefix("#/$defs/")], definitions, loader
        )
    yield schema
    for keyword in ("allOf", "anyOf", "oneOf"):
        for variant in schema.get(keyword, ()):
            yield from _schema_variants(node, variant, definitions, loader)
    # Plugin configuration types are selected by the containing plugin's type.
    if "if" in schema and isinstance(node, yaml.MappingNode):
        discriminator = loader.construct_document(deepcopy(node))
        branch = (
            "then"
            if Draft202012Validator(schema["if"]).is_valid(discriminator)
            else "else"
        )
        yield from _schema_variants(node, schema.get(branch), definitions, loader)


def _preserve_scalar_aliases(
    node: yaml.Node,
    schemas: Iterable[_Schema | bool | None],
    definitions: dict[str, _Schema],
    loader: yaml.SafeLoader,
    native: dict[yaml.Node, tuple[str, str | None]],
    ancestors: set[yaml.Node],
) -> yaml.Node:
    """Copy only paths that need a native scalar, leaving string aliases shared."""
    if node in ancestors:
        return node
    variants = tuple(
        variant
        for schema in schemas
        for variant in _schema_variants(node, schema, definitions, loader)
    )
    if not variants:
        return node
    if isinstance(node, yaml.ScalarNode):
        if node not in native:
            return node
        kind, text = native[node]
        if any(variant.get("type") in _NATIVE_TYPES[kind] for variant in variants):
            typed = copy(node)
            typed.tag, typed.value = f"tag:yaml.org,2002:{kind}", text
            return typed
        return node

    ancestors.add(node)
    try:
        if isinstance(node, yaml.MappingNode):
            loader.flatten_mapping(node)
            children = []
            for key, value in node.value:
                fields = (
                    (
                        variant.get("properties", {}).get(
                            key.value, variant.get("additionalProperties")
                        )
                        for variant in variants
                    )
                    if isinstance(key, yaml.ScalarNode)
                    else ()
                )
                children.append(
                    (
                        key,
                        _preserve_scalar_aliases(
                            value, fields, definitions, loader, native, ancestors
                        ),
                    )
                )
        else:
            items = tuple(variant.get("items") for variant in variants)
            children = [
                _preserve_scalar_aliases(
                    item, items, definitions, loader, native, ancestors
                )
                for item in node.value
            ]
    finally:
        ancestors.remove(node)
    if children == node.value:
        return node
    result = copy(node)
    result.value = children
    return result


def _is_plain_typed_scalar(node: yaml.Node, loader: yaml.SafeLoader) -> bool:
    """A plain scalar yaml.v2 types: any tag except ``!!str`` and ``!!binary``.

    yaml.v2 resolves the text of a plain scalar even under an explicit tag, so
    ``!!float 0123`` is 83 to the Router and the CLI reads it the same way.
    PyYAML does not record whether a tag was written, so a ``!!str`` tag counts
    as explicit only when implicit resolution would have chosen another tag;
    a plain ``1e3`` is implicitly a string to PyYAML but a float to yaml.v2,
    and must still be typed. A tag that contradicts the text, such as
    ``!!bool 8001``, makes the Router refuse the file while the CLI reads the
    number; that is the one remaining difference, and no working config
    carries such a tag.
    """
    if (
        not isinstance(node, yaml.ScalarNode)
        or node.style is not None
        or node.tag == _BINARY_TAG
    ):
        return False
    if node.tag != _STR_TAG:
        return True
    return loader.resolve(yaml.ScalarNode, node.value, (True, False)) == _STR_TAG


def _context_rule_nodes(
    root: yaml.Node, loader: yaml.SafeLoader
) -> Iterator[yaml.Node]:
    """Yield the context rule nodes of every recipe."""
    for recipe in _sequence_items(_child(root, loader, "recipes")):
        yield from _sequence_items(_child(recipe, loader, "signals", "context"))


def _child(
    node: yaml.Node | None, loader: yaml.SafeLoader, *keys: str
) -> yaml.Node | None:
    """Descend *keys* through mapping nodes; a duplicate key keeps its last value
    as ``construct_mapping`` does."""
    for key in keys:
        found = None
        for candidate, value_node in _mapping_items(node, loader):
            if candidate == key:
                found = value_node
        node = found
    return node


def _mapping_items(
    node: yaml.Node | None, loader: yaml.SafeLoader
) -> Iterator[tuple[str, yaml.Node]]:
    if not isinstance(node, yaml.MappingNode):
        return
    # Fold ``<<`` merge keys in place, as construct_mapping does later, so a
    # token count inherited through an anchor is typed too.
    loader.flatten_mapping(node)
    for key_node, value_node in node.value:
        if isinstance(key_node, yaml.ScalarNode):
            yield key_node.value, value_node


def _sequence_items(node: yaml.Node | None) -> Iterator[yaml.Node]:
    if isinstance(node, yaml.SequenceNode):
        yield from node.value
