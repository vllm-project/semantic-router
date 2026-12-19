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
both sides. Aliased decision priorities keep their original YAML type even
when they share a scalar with a normalized token count.
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import copy
from typing import IO, Any

import yaml

from cli.goyaml_scalars import router_scalar_text

TOKEN_COUNT_KEYS = frozenset({"min_tokens", "max_tokens"})

_STR_TAG = "tag:yaml.org,2002:str"
_NULL_TAG = "tag:yaml.org,2002:null"
_BINARY_TAG = "tag:yaml.org,2002:binary"


def safe_load_router_config(stream: str | bytes | IO[str] | IO[bytes]) -> Any:
    """Load one YAML document like ``yaml.safe_load``, with context band
    token counts typed as the Router's decoder types them."""
    loader = yaml.SafeLoader(stream)
    try:
        node = loader.get_single_node()
        if node is None:
            return None
        type_token_counts_like_router(node, loader)
        return loader.construct_document(node)
    finally:
        loader.dispose()


def type_token_counts_like_router(root: yaml.Node, loader: yaml.SafeLoader) -> None:
    """Rewrite every plain context band token count under *root* in place.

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
        return

    _preserve_shared_priorities(root, loader, token_counts)
    for value_node in token_counts:
        text = router_scalar_text(value_node.value)
        value_node.tag = _NULL_TAG if text is None else _STR_TAG
        value_node.value = "" if text is None else text


def _preserve_shared_priorities(
    root: yaml.Node, loader: yaml.SafeLoader, token_counts: set[yaml.Node]
) -> None:
    # An anchor and its aliases share a node. Preserve the original YAML type
    # for decision priorities while keeping token-count normalization visible
    # to aliases in string fields, such as context descriptions.
    for recipe in _sequence_items(_child(root, loader, "recipes")):
        for decision in _sequence_items(_child(recipe, loader, "decisions")):
            if not isinstance(decision, yaml.MappingNode):
                continue
            loader.flatten_mapping(decision)
            for index, (key_node, value_node) in enumerate(decision.value):
                if (
                    isinstance(key_node, yaml.ScalarNode)
                    and key_node.value == "priority"
                    and value_node in token_counts
                ):
                    decision.value[index] = key_node, copy(value_node)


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
