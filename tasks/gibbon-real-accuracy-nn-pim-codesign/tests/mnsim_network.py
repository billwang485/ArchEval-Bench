"""Explicit inference-only sequential builder using unmodified upstream MNSIM.

build_network(operators, *, input_shape, input_bits, input_scale, preprocessing,
              hardware_config, output_precision_policy, backend_root, backend_commit)

Shapes exclude the batch dimension. Supported operator dictionaries:
 conv: type,out_channels,kernel_size,stride,groups,padding,weight_bits,
       activation_bits,point_shift
 fc: type,out_features,weight_bits,activation_bits,point_shift
 bn: type,features,activation_bits (historical backend only; explicit frozen BN)
 relu/view: type only (view flattens all non-batch dimensions)
 pool: type,mode (AVE/MAX),kernel_size,stride,padding (integer)
Conv padding is {mode: zero, amount: integer} or
{mode: directional_k2, channel_partitions: [explicit channel counts]}.
Directional padding precedes both convolution-group and crossbar slicing. No
relationship between padding partitions and convolution groups is inferred.

All operations are explicit; no stem, stage boundaries, automatic BN, bias, preprocessing,
or graph internals are invented. preprocessing must be 'external': the trusted
loader supplies already transformed inputs. Pool/relu/view preserve precision
metadata and do not perform an extra quantization. Pool uses upstream floor-mode
and, for AVE, count_include_pad=True. Convolutions have dilation=1 and bias=False.

Upstream bit-plane output rounds at input bits. The caller chooses one policy:
 'upstream_native': preserve upstream mixed-bit output exactly, without an extra
 quantization; next-layer input metadata remains its frozen calibration state;
 'require_equal_bits': reject conv/fc with unequal input/output activation bits;
 'requantize_after_upstream': additionally round/clamp to requested output bits.
The requantize_after_upstream policy rounds twice. Weight and declared output
precisions are per operator. Native geometry distinguishes actual output rounding
bits (input bits) from declared output metadata. BN rounds at its own
activation_bits; relu/pool/view preserve
these metadata values without adding quantization.

Frozen state includes every upstream split weight, bit_scale_list and last_value.
No calibration/training path is exposed. Geometry describes group connectivity,
padding, splits and output assembly; it does not include hardware assembly,
padding/data-movement costs or schedule groups.
Historical BN uses saved running statistics and last_value in SINGLE_FIX_TEST.
The later pin is rejected for BN because its activation quantizer mutates ranges
in eval. BN after every conv is a caller-declared convention of the official
MNSIM network factory.
Global quantizer variables are restored on exit; concurrent calls are unsupported.
"""
from __future__ import annotations

import copy
import inspect
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mnsim_accuracy import validate_state, verify_backend, HISTORICAL_MNSIM_COMMIT
from paper_padding import PaperK2Padding, K2_QUARTER_PADDINGS


class NetworkError(ValueError):
    """Invalid explicit graph, frozen metadata, bit weights, or execution state."""


def _fields(value, keys, label):
    if type(value) is not dict or set(value) != set(keys.split()):
        raise NetworkError(f"{label} fields differ from the explicit schema")


def _integer(value, label, minimum=1, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise NetworkError(f"invalid {label}")
    return value


def _positive(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise NetworkError(f"{label} must be finite and positive")
    return float(value)


def split_layer_name(layer):
    """Native checkpoint namespace, without adding aliases to backend modules."""
    if hasattr(layer, "sublayer_list"):
        return "sublayer_list"
    if hasattr(layer, "layer_list"):
        return "layer_list"
    raise NetworkError("unsupported upstream split-weight container")


def split_weight_modules(layer):
    return getattr(layer, split_layer_name(layer))


def _reset(q, metadata):
    q.last_activation_bit, q.last_activation_scale = metadata
    q.last_weight_bit = q.last_weight_scale = None


def _close(a, b):
    # Checkpoints normally serialize scale metadata as float32.
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)


class _Operation(nn.Module):
    def __init__(self):
        super().__init__()
        self.groups = nn.ModuleList()
        self.padding = None
        self.straight = None


class TrustedSequential(nn.Module):
    """NetworkGraph-compatible get_weights/set_weights_forward, strict safe state.

    Construct via build_network. Adapter load_state_dict(strict=True) is supported.
    No permissive loading or assignment/dtype replacement is accepted. Constructor
    weights are upstream placeholders: negative scale sentinels prevent scoring.
    """
    def __init__(self, operators, *, input_shape, input_bits, input_scale,
                 preprocessing, hardware_config, output_precision_policy,
                 backend_root, backend_commit):
        super().__init__()
        self.backend_verification = verify_backend(backend_root, backend_commit)
        from MNSIM.Interface import quantize
        expected = Path(backend_root).resolve() / "MNSIM/Interface/quantize.py"
        if Path(inspect.getsourcefile(quantize.QuantizeLayer)).resolve() != expected:
            raise NetworkError("QuantizeLayer import differs from verified backend root")
        if Path(inspect.getsourcefile(quantize.StraightLayer)).resolve() != expected:
            raise NetworkError("StraightLayer import differs from verified backend root")
        self._quantize = quantize
        if type(input_shape) not in (list, tuple) or len(input_shape) not in (1, 3):
            raise NetworkError("input_shape must be [features] or [channels,height,width]")
        shape = tuple(_integer(x, "input dimension") for x in input_shape)
        input_bits = _integer(input_bits, "input_bits", 2, 16)
        input_scale = _positive(input_scale, "input_scale")
        if preprocessing != "external":
            raise NetworkError("preprocessing must explicitly be external")
        if output_precision_policy not in ("upstream_native", "require_equal_bits", "requantize_after_upstream"):
            raise NetworkError("explicit output_precision_policy is required")
        _fields(hardware_config, "xbar_size type xbar_polarity DAC_num weight_bit input_bit ADC_quantize_bit", "hardware")
        for key in ("xbar_size", "DAC_num"):
            _integer(hardware_config[key], key)
        for key in ("weight_bit", "input_bit", "ADC_quantize_bit"):
            _integer(hardware_config[key], key, 1, 16)
        _integer(hardware_config["type"], "hardware type", 0, 1)
        _integer(hardware_config["xbar_polarity"], "xbar_polarity", 1, 2)
        if hardware_config["DAC_num"] > hardware_config["xbar_size"]:
            raise NetworkError("DAC_num cannot exceed xbar_size")
        if type(operators) is not list or not operators:
            raise NetworkError("operators must be a nonempty list of configs")
        self.input_params = {"input_shape": (1, *shape), "activation_bit": input_bits,
                             "activation_scale": input_scale}
        self.hardware_config = copy.deepcopy(hardware_config)
        backend_hardware = copy.deepcopy(hardware_config)
        if backend_commit == HISTORICAL_MNSIM_COMMIT:
            if hardware_config["type"] != 0 or hardware_config["xbar_polarity"] != 2:
                raise NetworkError("historical accuracy supports analog differential bit planes only")
            # Historical source reads quantize_bit directly, without the newer
            # DAC-count ADC extension. Translate the field name, not arithmetic.
            backend_hardware["quantize_bit"] = hardware_config["ADC_quantize_bit"]
        self.backend_hardware_config = backend_hardware
        self.output_precision_policy = output_precision_policy
        self.operations = nn.ModuleList()
        self._geometry = []
        current_bits = input_bits
        actual_bits = input_bits
        slot = 0
        # Upstream torch modules initialize parameters. Preserve process RNG and
        # require a complete calibrated checkpoint before any evaluation.
        with torch.random.fork_rng(devices=[]):
            for index, raw in enumerate(operators):
                if type(raw) is not dict or type(raw.get("type")) is not str:
                    raise NetworkError("operator must be a config dictionary")
                cfg = copy.deepcopy(raw)
                kind = cfg["type"]
                operation = _Operation()
                row = {"index": index, "type": kind, "input_shape": list(shape),
                       "input_bits": current_bits, "config": cfg, "groups": [],
                       "bit_weight_indices": []}
                if kind in ("conv", "fc"):
                    keys = ("type out_channels kernel_size stride groups padding weight_bits activation_bits point_shift"
                            if kind == "conv" else "type out_features weight_bits activation_bits point_shift")
                    _fields(cfg, keys, kind)
                    wb = _integer(cfg["weight_bits"], "weight_bits", 2, 16)
                    ab = _integer(cfg["activation_bits"], "activation_bits", 2, 16)
                    if type(cfg["point_shift"]) not in (int, float) or not math.isfinite(cfg["point_shift"]):
                        raise NetworkError("point_shift must be explicit and finite")
                    if output_precision_policy == "require_equal_bits" and current_bits != ab:
                        raise NetworkError("upstream rounds at input bits; unequal output bits require explicit requantization")
                    quant = {"weight_bit": wb, "activation_bit": ab, "point_shift": cfg["point_shift"]}
                    if kind == "conv":
                        if len(shape) != 3:
                            raise NetworkError("conv requires CHW input")
                        channels, height, width = shape
                        out = _integer(cfg["out_channels"], "out_channels")
                        count = _integer(cfg["groups"], "groups")
                        kernel = _integer(cfg["kernel_size"], "kernel_size", 1, 3)
                        stride = _integer(cfg["stride"], "stride", 1, 2)
                        if channels % count or out % count:
                            raise NetworkError("input/output channels must divide convolution groups exactly")
                        if hardware_config["xbar_size"] < kernel * kernel:
                            raise NetworkError("crossbar cannot hold one kernel")
                        pad = cfg["padding"]
                        if type(pad) is not dict:
                            raise NetworkError("conv padding policy must be explicit")
                        if pad.get("mode") == "directional_k2":
                            _fields(pad, "mode channel_partitions", "directional padding")
                            if kernel != 2:
                                raise NetworkError("directional_k2 requires kernel_size=2")
                            operation.padding = PaperK2Padding(channel_partitions=pad["channel_partitions"])
                            if sum(operation.padding.channel_partitions) != channels:
                                raise NetworkError("padding partitions must cover whole input")
                            height, width = height + 1, width + 1
                            amount = 0
                            row["quarter_paddings"] = [list(p) for p in K2_QUARTER_PADDINGS]
                        else:
                            _fields(pad, "mode amount", "zero padding")
                            if pad["mode"] != "zero":
                                raise NetworkError("unknown padding mode")
                            amount = _integer(pad["amount"], "padding amount", 0)
                        output_shape = (out, (height + 2 * amount - kernel) // stride + 1,
                                        (width + 2 * amount - kernel) // stride + 1)
                        row["padded_input_shape"] = [channels, height, width]
                        layer_config = {"type": "conv", "in_channels": channels // count,
                                        "out_channels": out // count, "kernel_size": kernel,
                                        "stride": stride, "padding": amount, "depthwise": "normal"}
                    else:
                        if len(shape) != 1:
                            raise NetworkError("fc requires explicit view before spatial inputs")
                        channels = shape[0]
                        count = 1
                        out = _integer(cfg["out_features"], "out_features")
                        output_shape = (out,)
                        layer_config = {"type": "fc", "in_features": channels, "out_features": out}
                    if min(output_shape) <= 0:
                        raise NetworkError("operator produces nonpositive output dimensions")
                    for group in range(count):
                        layer = quantize.QuantizeLayer(backend_hardware, layer_config, quant)
                        operation.groups.append(layer)
                        row["groups"].append({"input_slice": [group * (channels // count), (group + 1) * (channels // count)],
                                              "output_slice": [group * (out // count), (group + 1) * (out // count)],
                                              "state_prefix": f"operations.{index}.groups.{group}",
                                              "weight_shapes": [list(m.weight.shape) for m in split_weight_modules(layer)],
                                              "layer_config": copy.deepcopy(layer.layer_config)})
                        row["bit_weight_indices"].append(slot)
                        slot += 1
                    row["assembly"] = "channel_concat" if count > 1 else "identity"
                    row["upstream_output_rounding_bits"] = current_bits
                    actual_bits = ab if output_precision_policy == "requantize_after_upstream" else current_bits
                    current_bits = ab
                else:
                    if kind in ("relu", "view"):
                        _fields(cfg, "type", kind)
                        output_shape = (math.prod(shape),) if kind == "view" else shape
                        layer_config = {"type": kind}
                    elif kind == "bn":
                        _fields(cfg, "type features activation_bits", "bn")
                        if backend_commit != HISTORICAL_MNSIM_COMMIT:
                            raise NetworkError("BN requires historical frozen-range semantics; later backend mutates ranges")
                        features = _integer(cfg["features"], "BN features")
                        if len(shape) != 3 or features != shape[0]:
                            raise NetworkError("BN features must equal CHW input channels")
                        current_bits = _integer(cfg["activation_bits"], "BN activation_bits", 2, 16)
                        actual_bits = current_bits
                        output_shape = shape
                        layer_config = {"type": "bn", "features": features}
                        row["state_prefix"] = f"operations.{index}.straight"
                        row["normalization"] = "upstream_BatchNorm2d_frozen_inference"
                    elif kind == "pool":
                        _fields(cfg, "type mode kernel_size stride padding", "pool")
                        if len(shape) != 3 or cfg["mode"] not in ("AVE", "MAX"):
                            raise NetworkError("pool requires CHW and explicit AVE/MAX mode")
                        k = _integer(cfg["kernel_size"], "pool kernel")
                        s = _integer(cfg["stride"], "pool stride")
                        p = _integer(cfg["padding"], "pool padding", 0, k // 2)
                        output_shape = (shape[0], (shape[1] + 2*p - k)//s + 1, (shape[2] + 2*p - k)//s + 1)
                        if min(output_shape) <= 0:
                            raise NetworkError("pool produces nonpositive dimensions")
                        layer_config = {**cfg, "type": "pooling"}
                    else:
                        raise NetworkError(f"unsupported operator: {kind}")
                    # BN alone quantizes here; other supported StraightLayers preserve metadata.
                    operation.straight = quantize.StraightLayer(backend_hardware, layer_config,
                                                               {"activation_bit": current_bits, "weight_bit": 0})
                    row["bit_weight_indices"].append(slot)
                    slot += 1
                shape = output_shape
                row.update(output_shape=list(shape), output_bits=current_bits,
                           declared_output_bits=current_bits, actual_output_rounding_bits=actual_bits)
                self.operations.append(operation)
                self._geometry.append(row)
        if not any(op.groups for op in self.operations):
            raise NetworkError("graph must contain a conv or fc")
        self._cached_weight_layout = None
        self._validated_versions = None
        self.eval()

    def geometry_descriptor(self):
        """Detached shared geometry; no assertion that group assembly is free."""
        return {"schema_version": "1.0", "operators": copy.deepcopy(self._geometry),
                "hardware_config": copy.deepcopy(self.hardware_config),
                "backend_hardware_config": copy.deepcopy(self.backend_hardware_config),
                "output_precision_policy": self.output_precision_policy,
                "group_assembly_cost_accounted": False, "padding_movement_cost_accounted": False}

    def _metadata(self, state):
        incoming = (self.input_params["activation_bit"], self.input_params["activation_scale"])
        all_outputs = []
        for index, operation in enumerate(self.operations):
            outputs, inputs = [], []
            for group, layer in enumerate(operation.groups):
                prefix = f"operations.{index}.groups.{group}."
                table = state[prefix + "bit_scale_list"]
                bits, scale = int(table[0, 0].item()), float(table[0, 1].item())
                if bits != incoming[0] or not _close(scale, incoming[1]):
                    raise NetworkError("frozen input quantizer metadata differs from preceding operator")
                output_bits = layer.quantize_config["activation_bit"]
                output_scale = float(state[prefix + "last_value"].item()) / (2 ** (output_bits - 1) - 1)
                if not _close(float(table[2, 1].item()), output_scale):
                    raise NetworkError("saved output scale differs from last_value/output bits")
                inputs.append((bits, scale))
                outputs.append((output_bits, output_scale))
            if outputs:
                if any(x != inputs[0] for x in inputs) or any(x != outputs[0] for x in outputs):
                    raise NetworkError("groups must have common equal input and output quantizer metadata")
                incoming = outputs[0]
            elif operation.straight.layer_config["type"] == "bn":
                bits = operation.straight.quantize_config["activation_bit"]
                value = float(state[f"operations.{index}.straight.last_value"].item())
                incoming = (bits, value / (2 ** (bits - 1) - 1))
            all_outputs.append(incoming)
        return all_outputs

    def _validate_state(self, state):
        validate_state(self, dict(state))
        for index, operation in enumerate(self.operations):
            if operation.straight is not None and operation.straight.layer_config["type"] == "bn":
                prefix = f"operations.{index}.straight.layer."
                if (not bool((state[prefix + "running_var"] >= 0).all())
                        or int(state[prefix + "num_batches_tracked"].item()) < 0):
                    raise NetworkError("invalid BN running variance/count")
        return self._metadata(state)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if strict is not True or assign is not False:
            raise NetworkError("only strict loading without assign is supported")
        self._validate_state(state_dict)
        result = super().load_state_dict(state_dict, strict=True, assign=False)
        self._cached_weight_layout = None
        self._validated_versions = self._state_versions()
        return result

    def get_weights(self):
        self._validate_state(self.state_dict())
        result = []
        for operation in self.operations:
            if operation.groups:
                result.extend(layer.get_bit_weights() for layer in operation.groups)
            else:
                result.append(operation.straight.get_bit_weights())
        self._cached_weight_layout = self._weight_layout()
        self._validated_versions = self._state_versions()
        return result

    def _state_versions(self):
        # Tensor identity/version checks are O(number of tensors), with no reads
        # or CPU transfers of full parameter data. Revalidate after load/.to/edit.
        return tuple((id(t), t._version, t.dtype, t.device)
                     for t in (*self.parameters(), *self.buffers()))

    def _runtime_metadata(self):
        if self._validated_versions != self._state_versions():
            raise NetworkError("state changed or is unvalidated; load validated state/get_weights again")
        state = {}
        for index, operation in enumerate(self.operations):
            if operation.straight is not None and operation.straight.layer_config["type"] == "bn":
                state[f"operations.{index}.straight.last_value"] = operation.straight.last_value
            for group, layer in enumerate(operation.groups):
                prefix = f"operations.{index}.groups.{group}."
                state[prefix + "bit_scale_list"] = layer.bit_scale_list
                state[prefix + "last_value"] = layer.last_value
        return self._metadata(state)

    def _weight_layout(self):
        # Validate externally perturbed weights without re-encoding every weight
        # tensor on every heldout batch. Shapes/keys depend only on trusted modules.
        result = []
        for operation in self.operations:
            if not operation.groups:
                result.append(None)
            for layer in operation.groups:
                hw = layer.hardware_config
                bits = layer.quantize_config["weight_bit"]
                planes = math.ceil((bits - 1 if hw["xbar_polarity"] == 2 else bits) / hw["weight_bit"])
                entry = {}
                for split, sublayer in enumerate(split_weight_modules(layer)):
                    for plane in range(planes):
                        base = f"split{split}_weight{plane}"
                        suffixes = ("_positive", "_negative") if hw["xbar_polarity"] == 2 else ("",)
                        for suffix in suffixes:
                            entry[base + suffix] = tuple(sublayer.weight.shape)
                result.append(entry)
        return tuple(None if entry is None else tuple(sorted(entry.items())) for entry in result)

    def set_weights_forward(self, images, net_bit_weights, adc_action):
        if any(m.training for m in self.modules()):
            raise NetworkError("evaluation mode is required")
        if adc_action not in ("SCALE", "FIX"):
            raise NetworkError("adc_action must explicitly be SCALE or FIX")
        expected_shape = tuple(self.input_params["input_shape"][1:])
        if (not isinstance(images, torch.Tensor) or tuple(images.shape[1:]) != expected_shape
                or images.shape[0] <= 0 or not images.is_floating_point() or not torch.isfinite(images).all()):
            raise NetworkError("input differs from explicit shape or is nonfinite")
        output_metadata = self._runtime_metadata()
        if self._cached_weight_layout is None:
            self._cached_weight_layout = self._weight_layout()
        expected_weights = self._cached_weight_layout
        if type(net_bit_weights) is not list or len(net_bit_weights) != len(expected_weights):
            raise NetworkError("bit-weight layer count differs")
        for actual, expected in zip(net_bit_weights, expected_weights):
            if expected is None:
                if actual is not None:
                    raise NetworkError("straight operators require None bit weights")
            elif (not isinstance(actual, dict) or set(actual) != {k for k, _ in expected}
                  or any(not isinstance(actual[k], np.ndarray) or actual[k].shape != shape
                         or actual[k].dtype.kind not in "fiu" or not np.isfinite(actual[k]).all() for k, shape in expected)):
                raise NetworkError("invalid bit-weight key, shape, dtype or value")
        q = self._quantize
        names = ("last_activation_bit", "last_activation_scale", "last_weight_bit", "last_weight_scale")
        previous = [getattr(q, name) for name in names]
        incoming = (self.input_params["activation_bit"], self.input_params["activation_scale"])
        slot = 0
        try:
            with torch.inference_mode():
                for index, (operation, row) in enumerate(zip(self.operations, self._geometry)):
                    if operation.groups:
                        padded = operation.padding(images) if operation.padding is not None else images
                        outputs = []
                        for layer, group in zip(operation.groups, row["groups"]):
                            _reset(q, incoming)
                            start, stop = group["input_slice"]
                            output = layer.set_weights_forward(padded[:, start:stop], net_bit_weights[slot], adc_action)
                            slot += 1
                            if self.output_precision_policy == "requantize_after_upstream":
                                bits, scale = output_metadata[index]
                                threshold = 2 ** (bits - 1) - 1
                                output = torch.clamp(torch.round(output / scale), -threshold, threshold) * scale
                            outputs.append(output)
                        images = torch.cat(outputs, dim=1)
                    else:
                        _reset(q, incoming)
                        images = operation.straight(images.contiguous(), method="SINGLE_FIX_TEST", adc_action=adc_action)
                        slot += 1
                    if tuple(images.shape[1:]) != tuple(row["output_shape"]) or not torch.isfinite(images).all():
                        raise NetworkError("upstream output geometry differs or is nonfinite")
                    incoming = output_metadata[index]
                    _reset(q, incoming)
                return images
        finally:
            for name, value in zip(names, previous):
                setattr(q, name, value)

    def forward(self, *args, **kwargs):
        raise NetworkError("use set_weights_forward with explicit bit weights and ADC action; no training/calibration forward")


def build_network(operators, **explicit_arguments):
    """Build from the documented config-only schema; never accept constructors."""
    return TrustedSequential(operators, **explicit_arguments)
