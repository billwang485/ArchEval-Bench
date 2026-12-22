"""Parse explicit, per-Einsum LoopTrees without executing candidate content."""
from __future__ import annotations

from collections import Counter
import re

MAX_BYTES = 2 * 1024 * 1024
MAX_NODES = 10000
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
KINDS = {"Storage", "Compute", "Temporal", "Spatial"}
FIELDS = {
    "Storage": {"type", "component", "tensors", "persistent"},
    "Compute": {"type", "component", "einsum"},
    "Temporal": {"type", "rank_variable", "tile_shape", "initial_tile_shape"},
    "Spatial": {"type", "rank_variable", "tile_shape", "initial_tile_shape", "name", "component"},
}


class MappingContractError(ValueError):
    pass


def identifier(value, label):
    if not isinstance(value, str) or len(value) > 128 or not IDENTIFIER.fullmatch(value):
        raise MappingContractError(f"{label} must be an explicit identifier")
    return value


def parse_mapping(text: str):
    from ruamel.yaml import YAML
    from ruamel.yaml.events import AliasEvent
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_BYTES:
        raise MappingContractError("Mapping exceeds the 2 MiB submission limit")
    if any(marker in text for marker in ("{{", "{%", "{#")):
        raise MappingContractError("Submit a concrete mapping without templates")
    yaml = YAML(typ="safe")
    for kind in KINDS:
        def constructor(loader, node, kind=kind):
            value = loader.construct_mapping(node, deep=True)
            if "type" in value and value["type"] != kind:
                raise MappingContractError("Conflicting node type and YAML tag")
            return {**value, "type": kind}
        yaml.constructor.add_constructor("!" + kind, constructor)
    try:
        depth = count = 0
        for event in yaml.parse(text):
            count += 1
            if isinstance(event, AliasEvent):
                raise MappingContractError("YAML aliases are not accepted")
            if type(event).__name__ in {"MappingStartEvent", "SequenceStartEvent"}:
                depth += 1
            elif type(event).__name__ in {"MappingEndEvent", "SequenceEndEvent"}:
                depth -= 1
            if depth > 64 or count > 1000000:
                raise MappingContractError("Mapping exceeds structural limits")
        data = yaml.load(text)
    except MappingContractError:
        raise
    except Exception as error:
        raise MappingContractError("Invalid mapping YAML") from error
    if not isinstance(data, dict) or set(data) != {"mapping"}:
        raise MappingContractError("The only top-level field must be mapping")
    tree = data["mapping"]
    if not isinstance(tree, dict) or set(tree) != {"einsums"}:
        raise MappingContractError("mapping must contain only an einsums list")
    paths = tree["einsums"]
    if not isinstance(paths, list) or not paths:
        raise MappingContractError("einsums must be a nonempty list")
    result, count = [], 0
    for path in paths:
        if not isinstance(path, dict) or set(path) != {"einsum", "nodes"}:
            raise MappingContractError("Each Einsum requires einsum and nodes fields")
        name = identifier(path["einsum"], "einsum")
        if not isinstance(path["nodes"], list) or not path["nodes"]:
            raise MappingContractError("Each Einsum requires a nonempty linear nodes list")
        count += len(path["nodes"])
        if count > MAX_NODES:
            raise MappingContractError("Mapping exceeds the 10000 node limit")
        nodes = [validate_node(node) for node in path["nodes"]]
        if nodes[-1]["type"] != "Compute" or nodes[-1]["einsum"] != name:
            raise MappingContractError("Each path must end in its named Compute node")
        if any(node["type"] == "Compute" for node in nodes[:-1]):
            raise MappingContractError("A path contains exactly one final Compute node")
        result.append({"einsum": name, "nodes": nodes})
    return {"einsums": result}


def validate_node(node):
    if not isinstance(node, dict) or not isinstance(node.get("type"), str) or node["type"] not in KINDS:
        raise MappingContractError("Unsupported LoopTree node type")
    kind = node["type"]
    if set(node) - FIELDS[kind]:
        raise MappingContractError("Unsupported fields for " + kind)
    result = {"type": kind}
    if kind in {"Storage", "Compute", "Spatial"}:
        result["component"] = identifier(node.get("component"), "component")
    if kind == "Compute":
        result["einsum"] = identifier(node.get("einsum"), "einsum")
    if kind == "Storage":
        tensors = node.get("tensors")
        if not isinstance(tensors, list) or not tensors:
            raise MappingContractError("Storage requires an explicit nonempty tensors list")
        result["tensors"] = [identifier(tensor, "tensor") for tensor in tensors]
        if len(set(result["tensors"])) != len(tensors):
            raise MappingContractError("Duplicate storage tensor")
        # Persistence is a concrete allocation choice, checked against the workload.
        if type(node.get("persistent")) is not bool:
            raise MappingContractError("Storage persistent must be an explicit boolean")
        result["persistent"] = node["persistent"]
    if kind in {"Temporal", "Spatial"}:
        result["rank_variable"] = identifier(node.get("rank_variable"), "rank variable")
        for key in ("tile_shape", "initial_tile_shape"):
            if key not in node and key == "initial_tile_shape":
                continue
            value = node.get(key)
            if type(value) is not int or not 1 <= value <= 2**63 - 1:
                raise MappingContractError(key + " must be a concrete positive integer")
            result[key] = value
        if result.get("initial_tile_shape", result["tile_shape"]) != result["tile_shape"]:
            raise MappingContractError("initial_tile_shape must equal tile_shape when provided")
        if kind == "Spatial":
            name = node.get("name")
            result["name"] = name if type(name) is int and name >= 0 else identifier(name, "spatial dimension name")
    return result


def walk(tree):
    for path in tree["einsums"]:
        yield from path["nodes"]


def check_graph(tree, einsums, dependencies=()):
    names = [path["einsum"] for path in tree["einsums"]]
    if Counter(names) != Counter(einsums) or len(set(names)) != len(names):
        raise MappingContractError("Mapping must include every workload Einsum exactly once")
    order = {name: position for position, name in enumerate(names)}
    for producer, consumer in dependencies:
        if order[producer] >= order[consumer]:
            raise MappingContractError("Compute paths violate a workload dependency")


def official_pmappings(tree, af):
    return [af.mapping.Nested(nodes=[getattr(af.mapping, node["type"])(**{
        key: value for key, value in node.items() if key != "type"
    }) for node in path["nodes"]]) for path in tree["einsums"]]


def official_mapping(tree, af, spec):
    """Deterministically join fully specified paths, without searching decisions."""
    from accelforge.mapper.FFM._make_pmappings.make_pmappings import get_rank_variable_bounds_for_all_einsums
    return af.Mapping._from_pmappings(official_pmappings(tree, af),
        rank_variable_bounds=get_rank_variable_bounds_for_all_einsums(spec), _for_model=True)
