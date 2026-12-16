"""Export TrustedSequential geometry to the native MNSIM behavior-level graph.

export_mapping(geometry) returns {structure, coverage}. Invalid
geometry raises MappingError. Valid but unimplemented geometry returns structure
None and explicit coverage reasons: callers must not simulate a partial graph.

The declared virtual-padding/channel-layout profile supports grouped convolution,
directional K2 convolution, pooling and FC. Each group rounds tiles separately. ReLU/view are elided following the native interface convention, after their
shape/precision effects have been checked. No cost is invented for those nodes.
Concatenation is a contiguous logical layout; padding is static zero addressing.
Native communication and buffer-access approximations are retained, not exact routing.
Use mode=1 and multiple=1: the dependency proof requires raster-serial producers.
There is no independent requantizer cost model.
Coverage means representable native geometry, not paper equivalence, numerical
accuracy, complete physical overhead accounting, or a verified hardware INI.
The caller must bind the returned hardware configuration to its simulator INI.
No model imports, weights, training, simulator execution or file writes occur.
"""
from __future__ import annotations

import copy
import math


class MappingError(ValueError):
    """Malformed or internally inconsistent trusted geometry."""


def _int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise MappingError(f"{name} must be an integer >= {minimum}")
    return value


def _shape(value, name):
    if type(value) is not list or len(value) not in (1, 3):
        raise MappingError(f"{name} must be a feature or CHW list")
    return [_int(x, name) for x in value]


def _equal(actual, expected, name):
    if actual != expected:
        raise MappingError(f"inconsistent {name}: {actual!r} != {expected!r}")


def export_mapping(geometry: dict) -> dict:
    """Return an all-or-nothing NetStruct and per-operator mapping coverage.

    NetStruct uses the upstream list-of-layers/list-of-(dict, weights) layout.
    Weights are None: this export is for the current behavior-level hardware
    runner, not weight-dependent estimation. All relative edges refer to emitted
    native rows, never original operator indices.
    """
    if type(geometry) is not dict or geometry.get("schema_version") != "1.0":
        raise MappingError("expected geometry_descriptor schema_version 1.0")
    ops = geometry.get("operators")
    hardware = geometry.get("hardware_config")
    if type(ops) is not list or not ops or type(hardware) is not dict:
        raise MappingError("operators and hardware_config are required")
    xbar = _int(hardware.get("xbar_size"), "xbar_size")
    policy = geometry.get("output_precision_policy")
    if policy not in ("upstream_native", "require_equal_bits", "requantize_after_upstream"):
        raise MappingError("explicit output_precision_policy required")
    for key in ("group_assembly_cost_accounted", "padding_movement_cost_accounted"):
        if type(geometry.get(key)) is not bool:
            raise MappingError(f"{key} must be explicit boolean metadata")

    rows, coverage, unsupported = [], [], []
    layouts = []
    frontier = []
    discrepancies = []
    actual_rounding = None
    previous_shape = previous_bits = None
    slot = 0
    for index, op in enumerate(ops):
        if type(op) is not dict or type(op.get("index")) is not int or op["index"] != index:
            raise MappingError("operator indices must be consecutive integers")
        kind = op.get("type")
        cfg = op.get("config")
        if type(cfg) is not dict or cfg.get("type") != kind:
            raise MappingError("operator config/type mismatch")
        ins = _shape(op.get("input_shape"), "input_shape")
        outs = _shape(op.get("output_shape"), "output_shape")
        ib = _int(op.get("input_bits"), "input_bits", 2)
        ob = _int(op.get("output_bits"), "output_bits", 2)
        if previous_shape is not None:
            _equal(ins, previous_shape, "sequential shape")
            _equal(ib, previous_bits, "sequential precision")
        previous_shape, previous_bits = outs, ob
        groups = op.get("groups")
        if type(groups) is not list:
            raise MappingError("operator groups metadata required")
        reasons = []
        native = None
        entry = {"operator_index": index, "type": kind}
        if kind in ("conv", "fc"):
            actual_rounding = ob if policy == "requantize_after_upstream" else ib
            if "upstream_output_rounding_bits" in op:
                _equal(op["upstream_output_rounding_bits"], ib, "upstream rounding precision")
        elif kind == "bn":
            actual_rounding = ob
        elif actual_rounding is None:
            actual_rounding = ib
        if "declared_output_bits" in op:
            _equal(op["declared_output_bits"], ob, "declared output precision")
        if "actual_output_rounding_bits" in op or policy == "upstream_native":
            _equal(op.get("actual_output_rounding_bits"), actual_rounding, "actual rounding precision")
        if policy == "upstream_native" and actual_rounding != ob:
            discrepancies.append({"operator_index": index, "declared_output_bits": ob,
                                  "actual_output_rounding_bits": actual_rounding})

        if kind in ("conv", "fc"):
            wb = _int(cfg.get("weight_bits"), "weight_bits", 2)
            _equal(ob, cfg.get("activation_bits"), "output precision")
            if policy == "require_equal_bits":
                _equal(ob, ib, "require_equal_bits")
            count = _int(cfg.get("groups"), "groups") if kind == "conv" else 1
            _equal(len(groups), count, "group count")
            _equal(op.get("assembly"), "identity" if count == 1 else "channel_concat", "assembly")
            if kind == "conv":
                if len(ins) != 3 or len(outs) != 3:
                    raise MappingError("conv requires CHW shapes")
                k = _int(cfg.get("kernel_size"), "kernel_size")
                stride = _int(cfg.get("stride"), "stride")
                out = _int(cfg.get("out_channels"), "out_channels")
                if ins[0] % count or out % count or xbar < k*k:
                    raise MappingError("invalid group divisibility or crossbar kernel capacity")
                pad = cfg.get("padding")
                if type(pad) is not dict:
                    raise MappingError("explicit conv padding required")
                if pad.get("mode") == "zero":
                    p = _int(pad.get("amount"), "padding", 0)
                    padded = ins
                elif pad.get("mode") == "directional_k2":
                    _equal(k, 2, "directional kernel")
                    parts = pad.get("channel_partitions")
                    if (type(parts) not in (list, tuple) or not parts
                            or any(type(n) is not int or n <= 0 or n % 4 for n in parts)
                            or sum(parts) != ins[0]):
                        raise MappingError("invalid directional channel partitions")
                    _equal(op.get("quarter_paddings"),
                           [[0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 0]],
                           "direction ordering")
                    p = 0
                    padded = [ins[0], ins[1]+1, ins[2]+1]
                    # For every quarter, top/left are 0 or 1. A real tap is
                    # (s*y+ky-top, s*x+kx-left), ky/kx in {0,1}; its flattened
                    # source index is <= the clipped bottom/right index below.
                    # multiple=1 producer finish times are raster-monotonic, so
                    # waiting there bounds readiness of every channel subset.
                    # This proves readiness only, not traffic or EDP bounds.
                    entry["virtual_padding"] = {
                        "mode": "directional_k2_static_addressing",
                        "channel_partitions": list(parts),
                        "quarter_paddings": copy.deepcopy(op["quarter_paddings"]),
                        "source_index_bound": "(min(stride*y+2,H)-1)*W+min(stride*x+2,W)-1",
                        "materialized_copy": False,
                    }
                else:
                    reasons.append("padding_mode_unimplemented")
                    p, padded = 0, ins
                if pad.get("mode") in ("zero", "directional_k2"):
                    _equal(op.get("padded_input_shape"), padded, "padded input shape")
                    _equal(outs, [out, (padded[1]+2*p-k)//stride+1,
                                  (padded[2]+2*p-k)//stride+1], "conv output shape")
                if count != 1 and not rows:
                    reasons.append("native_scheduler_has_only_one_external_input_root")
                if k % 2 == 0 and pad.get("mode") != "directional_k2":
                    reasons.append("even_kernel_mapping_outside_current_slice")
                native = {"type": "conv", "Inputchannel": ins[0], "Outputchannel": out,
                          "Inputsize": ins[1:], "Outputsize": outs[1:], "Kernelsize": k,
                          "Stride": stride, "Padding": p, "Depthwise": "normal", "Weightbit": wb}
                expected_layer = {"type": "conv", "in_channels": ins[0]//count,
                                  "out_channels": out//count, "kernel_size": k,
                                  "stride": stride, "padding": p, "depthwise": "normal"}
                chunk = xbar // (k*k)
            else:
                if len(ins) != 1 or len(outs) != 1:
                    raise MappingError("fc requires explicit flattened input")
                out = _int(cfg.get("out_features"), "out_features")
                _equal(outs, [out], "fc output shape")
                native = {"type": "fc", "Infeature": ins[0], "Outfeature": out,
                          "Outputchannel": out, "Outputsize": [1, 1], "Weightbit": wb}
                expected_layer = {"type": "fc", "in_features": ins[0], "out_features": out}
                chunk = xbar
            for g, group in enumerate(groups):
                if type(group) is not dict or type(group.get("layer_config")) is not dict:
                    raise MappingError("invalid group geometry")
                _equal(group.get("input_slice"), [g*(ins[0]//count), (g+1)*(ins[0]//count)], "input slice")
                _equal(group.get("output_slice"), [g*(out//count), (g+1)*(out//count)], "output slice")
                _equal(group.get("state_prefix"), f"operations.{index}.groups.{g}", "state prefix")
                for key, value in expected_layer.items():
                    _equal(group["layer_config"].get(key), value, f"group layer {key}")
                sizes = [min(chunk, ins[0]//count-start) for start in range(0, ins[0]//count, chunk)]
                expected_weights = [[out//count, n, k, k] if kind == "conv" else [out, n] for n in sizes]
                _equal(group.get("weight_shapes"), expected_weights, "crossbar weight shapes")
            slots = count
        elif kind in ("bn", "relu", "view", "pool"):
            _equal(groups, [], "straight groups")
            _equal(ob, ib, "straight precision")
            slots = 1
            if kind in ("relu", "bn"):
                _equal(outs, ins, f"{kind} shape")
                if kind == "bn":
                    if len(ins) != 3:
                        raise MappingError("BN2d requires CHW shapes")
                    if "activation_bits" in cfg:
                        _equal(cfg["activation_bits"], ob, "BN activation bits")
                    if "features" in cfg:
                        _equal(cfg["features"], ins[0], "BN features")
                    entry["quantization"] = "official StraightLayer BN requantizes at unchanged declared bits"
            elif kind == "view":
                _equal(outs, [math.prod(ins)], "view shape")
                if len(ins) == 3:
                    for producer in frontier:
                        producer["range"] = [n*math.prod(ins[1:]) for n in producer["range"]]
            else:
                if len(ins) != 3 or len(outs) != 3:
                    raise MappingError("pool requires CHW shapes")
                if cfg.get("mode") not in ("AVE", "MAX"):
                    raise MappingError("pool mode must be AVE or MAX")
                k = _int(cfg.get("kernel_size"), "pool kernel")
                stride = _int(cfg.get("stride"), "pool stride")
                p = _int(cfg.get("padding"), "pool padding", 0)
                if p > k//2:
                    raise MappingError("invalid pool padding")
                _equal(outs, [ins[0], (ins[1]+2*p-k)//stride+1,
                              (ins[2]+2*p-k)//stride+1], "pool output shape")
                native = {"type": "pooling", "Inputchannel": ins[0], "Outputchannel": outs[0],
                          "Inputsize": ins[1:], "Outputsize": outs[1:], "Kernelsize": k,
                          "Stride": stride, "Padding": p, "Weightbit": 1, "mode": cfg["mode"]}
        else:
            slots = len(op.get("bit_weight_indices", []))
            reasons.append("operator_unimplemented")
        _equal(op.get("bit_weight_indices"), list(range(slot, slot+slots)), "bit-weight slot order")
        slot += slots
        if reasons:
            entry.update(status="unsupported", reasons=reasons)
            unsupported.extend({"operator_index": index, "reason": reason} for reason in reasons)
        elif native is None:
            entry.update(status="elided", native_layer_index=None,
                         reason="native_interface_elision_no_separate_cost")
        else:
            emitted, next_frontier = [], []
            subdivisions = count if kind == "conv" else 1
            for g in range(subdivisions):
                ni = len(rows)
                row = copy.deepcopy(native)
                ir = [g*(ins[0]//subdivisions), (g+1)*(ins[0]//subdivisions)]
                orange = [g*(outs[0]//subdivisions), (g+1)*(outs[0]//subdivisions)]
                if kind == "conv":
                    row.update(Inputchannel=ir[1]-ir[0], Outputchannel=orange[1]-orange[0])
                sources = []
                for producer in frontier:
                    lo = max(ir[0], producer["range"][0])
                    hi = min(ir[1], producer["range"][1])
                    if lo < hi:
                        sources.append({"native_layer_index": producer["native_layer_index"],
                                        "logical_input_range": [lo, hi],
                                        "producer_local_range": [lo-producer["range"][0], hi-producer["range"][0]],
                                        "consumer_local_range": [lo-ir[0], hi-ir[0]]})
                parents = [item["native_layer_index"] for item in sources]
                row.update(Layerindex=ni, Inputindex=[parent-ni for parent in parents] or [-1],
                           Outputindex=[], Inputbit=ib, outputbit=ob)
                rows.append([(row, None)])
                for parent in parents:
                    rows[parent][0][0]["Outputindex"].append(ni-parent)
                layouts.append({"native_layer_index": ni, "operator_index": index,
                                "group_index": g if kind == "conv" else None,
                                "input_range": ir, "output_range": orange,
                                "range_unit": "features" if kind == "fc" else "channels",
                                "sources": sources,
                                "state_prefix": groups[g]["state_prefix"] if kind in ("conv", "fc") else None})
                emitted.append(ni)
                next_frontier.append({"native_layer_index": ni, "range": orange})
            frontier = next_frontier
            entry.update(status="native", native_layer_index=emitted[0] if len(emitted)==1 else None,
                         native_layer_indices=emitted)
        coverage.append(entry)

    if not unsupported and (not rows or rows[0][0][0]["type"] != "conv"):
        unsupported.append({"operator_index": None, "reason": "native_latency_requires_first_compute_conv"})
    if len(frontier) > 1:
        unsupported.append({"operator_index": None, "reason": "native_scheduler_requires_single_terminal_layer"})
    # No row index from a partial graph is actionable when any operator is unsupported.
    if unsupported:
        for entry in coverage:
            entry["native_layer_index"] = None
            entry["native_layer_indices"] = []
    return {"structure": None if unsupported else rows,
            "coverage": {
                "supported": not unsupported, "complete": not unsupported,
                "scope": "native_behavior_level_geometry_only",
                "mapping_profile": "virtual_padding_contiguous_groups_v1",
                "required_execution": {"latency_mode": 1, "multiple": 1, "disable_pipeline": False},
                "channel_layout": [] if unsupported else layouts,
                "operators": coverage, "unsupported": unsupported,
                "hardware_config": copy.deepcopy(hardware), "hardware_ini_verified": False,
                "output_precision_policy": policy,
                "numeric_precision_discrepancies": discrepancies,
                "limitations": ([
                    "Upstream native mixed-bit rounding differs from declared outputbit; hardware retains official requested outputbit. No extra quantizer is inserted."
                ] if discrepancies else []) + [
                    "Groups use separate native rows and per-group tile rounding; concatenation is logical contiguous layout with no materialized copy.",
                    "Directional K2 uses original Inputsize, actual ceil output dimensions and static zero addressing; source readiness is conservatively bounded, not an EDP bound.",
                    "Native fanout uses full output-channel volumes and maximum destination distance; channel ranges do not implement slice-specific traffic or contention.",
                    "Native buffer-access estimates are retained, including virtual zero positions; no physical padding buffer or new address-generator cost is added.",
                    "BN/ReLU/view use native interface elision; no separate physical cost is claimed.",
                    "AVE/MAX are preserved as metadata; native pooling cost is not mode-specific.",
                    "Additional requantization cost is not modeled by native MNSIM.",
                    "Weights are absent; weight-dependent estimation is not supported.",
                    "No claim of paper equivalence or full paper search-space coverage.",
                ]}}
