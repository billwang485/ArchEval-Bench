"""Design schema 4.0 and explicit MNSIM graph construction.

A 3x3 stem, three stages with per-block channel/kernel/group choices, two
stride-2 boundary convolutions, global average pooling and a 10-way linear head.
Even kernels use the global channel-quarter ordering defined below. Evaluator
quantizer settings are supplied by its trusted profile.
"""
from __future__ import annotations

import copy

BLOCKS = {2, 4, 6, 8, 10}
CHANNELS = {16, 32, 48, 64, 80, 96}
GROUPS = {1, 2, 4, 8, 16}
BITS = {5, 7, 9}
SCHEMA_VERSION = "4.0"


class PaperDesignError(ValueError):
    pass


def _fields(value, names, label):
    if type(value) is not dict or set(value) != set(names.split()):
        raise PaperDesignError(f"{label} fields differ from schema {SCHEMA_VERSION}")


def _choice(value, choices, label):
    if type(value) is not int or value not in choices:
        raise PaperDesignError(f"{label} is outside the declared search space")
    return value


def validate_paper_design(value):
    _fields(value, "schema_version model quantization hardware", "design")
    if value["schema_version"] != SCHEMA_VERSION:
        raise PaperDesignError(f"paper design schema_version must be {SCHEMA_VERSION}")
    model, quant, hardware = value["model"], value["quantization"], value["hardware"]
    _fields(model, "stem_channels stages boundaries", "model")
    _fields(quant, "weight_bits activation_bits", "quantization")
    _fields(hardware, "xbar_size adc_bits dac_bits cell_bits", "hardware")
    incoming = _choice(model["stem_channels"], CHANNELS, "stem channels")
    if type(model["stages"]) is not list or len(model["stages"]) != 3:
        raise PaperDesignError("exactly three stages are required")
    if type(model["boundaries"]) is not list or len(model["boundaries"]) != 2:
        raise PaperDesignError("exactly two downsampling convolutions are required")

    def convolution(row):
        nonlocal incoming
        _fields(row, "channels kernel groups", "convolution")
        outgoing = _choice(row["channels"], CHANNELS, "channels")
        _choice(row["kernel"], {1, 2, 3}, "kernel")
        groups = _choice(row["groups"], GROUPS, "groups")
        if incoming % groups or outgoing % groups:
            raise PaperDesignError("convolution groups must divide input/output channels")
        incoming = outgoing

    count = 4  # stem, two boundaries, classifier
    for index, stage in enumerate(model["stages"]):
        if type(stage) is not list or len(stage) not in BLOCKS:
            raise PaperDesignError("each stage requires 2,4,6,8 or10 blocks")
        if index:
            convolution(model["boundaries"][index - 1])
        for row in stage:
            convolution(row)
        count += len(stage)
    for key in ("weight_bits", "activation_bits"):
        if type(quant[key]) is not list or len(quant[key]) != count:
            raise PaperDesignError(f"{key} must describe all {count} learned layers")
        for bit in quant[key]:
            _choice(bit, BITS, key)
    for key, choices in (("xbar_size", {32, 64, 128, 256}),
                         ("adc_bits", {4, 6, 8, 10}), ("dac_bits", {1, 2}),
                         ("cell_bits", {1, 2})):
        _choice(hardware[key], choices, key)
    return copy.deepcopy(value)


def paper_operators(design, *, point_shift):
    """One operator sequence for inference and hardware geometry generation."""
    clean = validate_paper_design(design)
    model, quant = clean["model"], clean["quantization"]
    operators = []
    precision_index = 0
    incoming = 3

    def convolution(row, stride):
        nonlocal precision_index, incoming
        kernel = row["kernel"]
        padding = ({"mode": "directional_k2", "channel_partitions": [incoming]}
                   if kernel == 2 else {"mode": "zero", "amount": kernel // 2})
        operators.extend([{
            "type": "conv", "out_channels": row["channels"], "kernel_size": kernel,
            "stride": stride, "groups": row["groups"], "padding": padding,
            "weight_bits": quant["weight_bits"][precision_index],
            "activation_bits": quant["activation_bits"][precision_index],
            "point_shift": point_shift,
        }, {"type": "bn", "features": row["channels"],
            "activation_bits": quant["activation_bits"][precision_index]},
           {"type": "relu"}])
        precision_index += 1
        incoming = row["channels"]

    convolution({"channels": model["stem_channels"], "kernel": 3, "groups": 1}, 1)
    for index, stage in enumerate(model["stages"]):
        if index:
            convolution(model["boundaries"][index - 1], 2)
        for row in stage:
            convolution(row, 1)
    operators.extend([
        {"type": "pool", "mode": "AVE", "kernel_size": 8, "stride": 8, "padding": 0},
        {"type": "view"},
        {"type": "fc", "out_features": 10,
         "weight_bits": quant["weight_bits"][precision_index],
         "activation_bits": quant["activation_bits"][precision_index],
         "point_shift": point_shift},
    ])
    return operators


def build_pim_model(design, simconfig_path, *, profile, backend_root, backend_commit):
    from mnsim_config import hardware_config_for_accuracy
    from mnsim_network import build_network

    _fields(profile, "input_bits input_scale point_shift output_precision_policy", "quantizer profile")
    return build_network(
        paper_operators(design, point_shift=profile["point_shift"]),
        input_shape=[3, 32, 32], input_bits=profile["input_bits"],
        input_scale=profile["input_scale"], preprocessing="external",
        hardware_config=hardware_config_for_accuracy(
            simconfig_path,
            historical_pim_type=0 if backend_commit == "7642c52c80c26a8e02a665dca9ada2db1a15d220" else None,
        ),
        output_precision_policy=profile["output_precision_policy"],
        backend_root=backend_root, backend_commit=backend_commit,
    )
