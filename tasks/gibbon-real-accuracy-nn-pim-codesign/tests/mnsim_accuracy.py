"""Inference-only adapter for explicitly verified MNSIM bit-weight accuracy path.

The trusted caller constructs NetworkGraph, translates configs, chooses explicit
noise/ADC settings, supplies a heldout loader, and installs the pinned backend.
Nothing here imports submitted constructors, uses pickle, trains, or calibrates.
A checkpoint must already contain initialized quantizer state. This adapter does
not translate design configurations.

Use evaluate_accuracy(net, safetensors_path, heldout_loader, expected_count=...,
    simconfig_path=..., settings={is_SAF: ..., is_Variation: ..., is_Rratio: ...,
    seed: ..., adc_action: 'SCALE' or 'FIX'}, backend_commit=..., backend_root=...).
The installed Python-source inventory must match the requested audited revision
or its exact historical accuracy-only subset. Full verification covers Python
sources; subset verification also pins SimConfig and excludes extra artifacts.
The optional weight_update callable is a trusted dependency-injection seam only.
Run in an isolated evaluator process: upstream quantizers and NumPy use global
state, so concurrent evaluation in the same process is unsupported.
"""
from __future__ import annotations

import ast
import configparser
import inspect
import json
import sys
import hashlib
import math
import os
from pathlib import Path
import stat
import tempfile
from typing import Any

import numpy as np
import torch
from safetensors.torch import load as load_safetensors

PINNED_MNSIM_COMMIT = "ca39ccb672b631c752dce0fb919e1bec434d8dee"
HISTORICAL_MNSIM_COMMIT = "7642c52c80c26a8e02a665dca9ada2db1a15d220"
# SHA-256 of sorted JSON [relative path, Git blob SHA-1] pairs for all MNSIM
# Python files. Derived from the recorded recursive Git trees of the pinned
# revisions (not CLI defaults).
_BACKEND_SOURCE_FINGERPRINTS = {
    PINNED_MNSIM_COMMIT: "54df8d648968f65fd63544350d5ca5e92f3e774ed03935efa7c1df86824849ac",
    HISTORICAL_MNSIM_COMMIT: "5c6acef85ff637c8bc0adfb8b1410a094d8541e334e61c76c74a585bc2fb2e6f",
}
# Exact 12-file, unmodified historical accuracy import closure. The standalone
# prune_agent_mnsim.py records its audited [path, Git blob] inventory. This is
# not a caller-supplied manifest or permission to accept arbitrary subsets.
_HISTORICAL_ACCURACY_SUBSET_SHA256 = "4495c44ef9b06e80e88061e2e9601aa7a7dfe4c899484ff8ad4a78ef1f0793fd"
_HISTORICAL_SIMCONFIG_SHA256 = "bf8ab288333e9da183f843053c4d0ab50bc7142a80f2647e4289a0f77e838700"
MAX_WEIGHTS_BYTES = 536_870_912
MAX_CONFIG_BYTES = 1_048_576


class AccuracyError(ValueError):
    """Invalid state, explicit settings, inputs, or backend evaluation output."""


def _read_regular(path, maximum: int, *, allow_empty: bool = False) -> bytes:
    """Read a bounded, non-symlink, single-link file from trusted storage.

    Ancestor directories must be protected by the caller (e.g. contract freeze).
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as source:
            before = os.fstat(source.fileno())
            if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                    or not (0 if allow_empty else 1) <= before.st_size <= maximum):
                raise AccuracyError("unsafe or oversized input file")
            data = source.read(maximum + 1)
            after = os.fstat(source.fileno())
            identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns,
                                  s.st_ctime_ns, s.st_nlink, s.st_mode)
            if (len(data) != before.st_size or len(data) > maximum
                    or identity(before) != identity(after)
                    or identity(after) != identity(os.stat(path, follow_symlinks=False))):
                raise AccuracyError("input file changed while reading")
            return data
    except OSError as exc:
        raise AccuracyError(f"cannot safely read input: {exc}") from exc


def verify_backend(backend_root, backend_commit: str) -> dict:
    """Verify full sources or the exact historical agent accuracy-only subset.

    No checkout execution or network access. The caller protects the installation
    against concurrent mutation and controls Python imports/bytecode caches. Git
    blob identifiers are computed from content, then bound to a SHA-256 inventory.
    Full installations retain Python-only verification. The subset also rejects
    extra files (including bytecode/Git/raw assets) and pins its base SimConfig.
    """
    if type(backend_commit) is not str or backend_commit not in _BACKEND_SOURCE_FINGERPRINTS:
        raise AccuracyError("backend_commit is not an audited supported revision")
    root = Path(backend_root).absolute()
    package = root / "MNSIM"
    if package.is_symlink() or not package.is_dir():
        raise AccuracyError("backend_root must contain a regular MNSIM directory")
    entries = []
    for directory, directories, files in os.walk(package, followlinks=False):
        for name in directories:
            if (Path(directory) / name).is_symlink():
                raise AccuracyError("symlink in backend source tree")
        directories[:] = [name for name in directories if name != "__pycache__"]
        for name in files:
            if not name.endswith(".py"):
                continue
            path = Path(directory) / name
            data = _read_regular(path, 4 * 1024 * 1024, allow_empty=True)
            blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            entries.append([path.relative_to(root).as_posix(), blob])
    fingerprint = hashlib.sha256(json.dumps(sorted(entries), separators=(",", ":")).encode()).hexdigest()
    source_scope = "full"
    if (backend_commit == HISTORICAL_MNSIM_COMMIT
            and fingerprint == _HISTORICAL_ACCURACY_SUBSET_SHA256):
        source_scope = "accuracy_subset"
        allowed = {entry[0] for entry in entries} | {"SimConfig.ini"}
        for directory, directories, files in os.walk(root, followlinks=False):
            for name in directories:
                if (Path(directory) / name).is_symlink():
                    raise AccuracyError("symlink in accuracy-only backend")
            for name in files:
                path = Path(directory) / name
                if path.is_symlink() or path.relative_to(root).as_posix() not in allowed:
                    raise AccuracyError("extra artifact in accuracy-only backend")
        if hashlib.sha256(_read_regular(root / "SimConfig.ini", MAX_CONFIG_BYTES)).hexdigest() != _HISTORICAL_SIMCONFIG_SHA256:
            raise AccuracyError("accuracy-only base SimConfig differs from historical source")
    elif fingerprint != _BACKEND_SOURCE_FINGERPRINTS[backend_commit]:
        raise AccuracyError("installed MNSIM Python sources differ from backend_commit")
    update = package / "Accuracy_Model/Weight_update.py"
    tree = ast.parse(_read_regular(update, MAX_CONFIG_BYTES).decode("utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "weight_update")
    arguments = function.args
    expected = ["SimConfig_path", "weight", "is_SAF", "is_Variation", "is_Rratio"]
    if ([arg.arg for arg in arguments.args] != expected or arguments.posonlyargs
            or arguments.kwonlyargs or arguments.vararg or arguments.kwarg
            or [ast.literal_eval(value) for value in arguments.defaults] != [0, 0, 0]):
        raise AccuracyError("historical/current weight_update API differs")
    return {"scope": "MNSIM Python source inventory", "source_sha256": fingerprint,
            "source_scope": source_scope,
            "python_file_count": len(entries), "backend_commit": backend_commit}


def _check_import_origin(backend_root, update) -> None:
    root = Path(backend_root).resolve()
    expected = root / "MNSIM/Accuracy_Model/Weight_update.py"
    if Path(inspect.getsourcefile(update) or "").resolve() != expected:
        raise AccuracyError("weight_update was imported from a different backend")
    for name, module in tuple(sys.modules.items()):
        if name == "MNSIM" or name.startswith("MNSIM."):
            filename = getattr(module, "__file__", None)
            if filename is None or not Path(filename).resolve().is_relative_to(root / "MNSIM"):
                raise AccuracyError("mixed MNSIM import origins")


def validate_settings(settings: Any) -> dict:
    """Require all flags, the NumPy seed, and ADC mode; no paper-derived defaults."""
    keys = {"is_SAF", "is_Variation", "is_Rratio", "seed", "adc_action"}
    if type(settings) is not dict or set(settings) != keys:
        raise AccuracyError("settings must explicitly specify noise flags, seed, and adc_action")
    for key in ("is_SAF", "is_Variation", "is_Rratio"):
        if type(settings[key]) is not int or settings[key] not in (0, 1):
            raise AccuracyError(f"{key} must be integer 0 or 1")
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] < 2**32:
        raise AccuracyError("seed must be a uint32 integer")
    if type(settings["adc_action"]) is not str or settings["adc_action"] not in ("SCALE", "FIX"):
        raise AccuracyError("adc_action must explicitly be SCALE or FIX")
    return dict(settings)


def _device_settings(data: bytes, backend_commit: str) -> dict:
    config = configparser.ConfigParser(interpolation=None)
    try:
        config.read_string(data.decode("utf-8"))
        device = config["Device level"]
        levels = int(device["Device_Level"])
        resistance = [float(x) for x in device["Device_Resistance"].split(",")]
        # Historical weight_update parses SAF tokens with int even when disabled.
        saf_parser = int if backend_commit == HISTORICAL_MNSIM_COMMIT else float
        saf = [saf_parser(x) for x in device["Device_SAF"].split(",")]
        variation = float(device["Device_Variation"])
    except (UnicodeError, ValueError, KeyError, configparser.Error) as exc:
        raise AccuracyError("explicit device noise/resistance settings are required in SimConfig") from exc
    if (levels < 2 or levels != len(resistance)
            or any(not math.isfinite(x) or x <= 0 for x in resistance)
            or len(saf) != 2 or any(not math.isfinite(x) or not 0 <= x <= 100 for x in saf)
            or sum(saf) > 100 or not math.isfinite(variation) or variation < 0):
        raise AccuracyError("invalid device noise/resistance settings")
    return {"Device_Level": levels, "Device_Resistance": resistance,
            "Device_SAF": saf, "Device_Variation": variation}


def _positive(value: torch.Tensor, name: str) -> None:
    if value.numel() == 0 or not bool(torch.all(value > 0)):
        raise AccuracyError(f"uninitialized/nonpositive quantizer state: {name}")


def validate_state(net: torch.nn.Module, state: dict) -> dict:
    """Check exact trusted state_dict keys/shapes/dtypes before loading any state."""
    expected = net.state_dict()
    if type(state) is not dict or set(state) != set(expected):
        raise AccuracyError("checkpoint keys differ from trusted network state")
    for name, reference in expected.items():
        value = state[name]
        if (not isinstance(value, torch.Tensor) or not isinstance(reference, torch.Tensor)
                or value.shape != reference.shape or value.dtype != reference.dtype
                or value.layout != torch.strided or value.is_complex()):
            raise AccuracyError(f"checkpoint shape/dtype differs: {name}")
        if not bool(torch.isfinite(value).all()):
            raise AccuracyError(f"nonfinite checkpoint tensor: {name}")
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "bit_scale_list":
            if value.shape != (3, 2):
                raise AccuracyError(f"unexpected MNSIM bit_scale_list shape: {name}")
            _positive(value[:, 1], name)
            bits = value[:, 0]
            if not bool(((bits >= 2) & (bits == bits.round())).all()):
                raise AccuracyError(f"invalid quantizer bit widths: {name}")
        elif leaf == "last_value" or "scale" in leaf.lower():
            _positive(value, name)
    # Stored output/weight bit widths must agree with trusted layer configuration.
    for prefix, module in net.named_modules():
        key = (prefix + "." if prefix else "") + "bit_scale_list"
        quant = getattr(module, "quantize_config", None)
        if key in state and quant is not None:
            if (state[key][1, 0].item() != quant["weight_bit"]
                    or state[key][2, 0].item() != quant["activation_bit"]):
                raise AccuracyError(f"quantizer bits differ from trusted config: {key}")
    params = getattr(net, "input_params", None)
    if params is not None:
        scale = params.get("activation_scale")
        bit = params.get("activation_bit")
        if (type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0
                or type(bit) is not int or bit < 2):
            raise AccuracyError("trusted input quantizer must be initialized")
    return state


def load_validated_state(net: torch.nn.Module, path) -> dict:
    """Decode safetensors only; no torch.load/pickle or checkpoint constructors."""
    data = _read_regular(path, MAX_WEIGHTS_BYTES)
    try:
        state = load_safetensors(data)
    except Exception as exc:
        raise AccuracyError("invalid safetensors checkpoint") from exc
    return validate_state(net, state)


def _bit_signature(weights) -> list:
    if not isinstance(weights, list) or not weights:
        raise AccuracyError("backend bit weights must be a nonempty layer list")
    signature = []
    populated = False
    for layer in weights:
        if layer is None:
            signature.append(None)
            continue
        if not isinstance(layer, dict) or not layer:
            raise AccuracyError("invalid bit-weight layer")
        entry = {}
        for key, value in layer.items():
            if (type(key) is not str or not isinstance(value, np.ndarray)
                    or value.size == 0 or value.dtype.kind not in "fiu"
                    or not np.isfinite(value).all()):
                raise AccuracyError("invalid/nonfinite bit-weight array")
            entry[key] = value.shape
        populated = True
        signature.append(entry)
    if not populated:
        raise AccuracyError("backend returned no bit weights")
    return signature


def evaluate_accuracy(net: torch.nn.Module, safetensors_path, heldout_loader, *,
                      expected_count: int, simconfig_path, settings: dict,
                      backend_commit: str, backend_root, weight_update=None) -> dict:
    """Evaluate every supplied heldout batch through MNSIM's ADC/noise path.

    net and weight_update are trusted objects, never submission-derived callables.
    net retains loaded weights; its prior per-module training modes are restored.
    Inputs are moved to its existing device, never silently cast to another dtype.
    NumPy's process RNG is restored even if weight_update raises. Sample count is
    exact; duplicate-sample/split provenance remains the trusted loader's concern.
    """
    settings = validate_settings(settings)
    if type(expected_count) is not int or expected_count <= 0:
        raise AccuracyError("expected_count must be a positive integer")
    provenance = verify_backend(backend_root, backend_commit)
    if not isinstance(net, torch.nn.Module):
        raise AccuracyError("net must be a trusted torch module")
    config_bytes = _read_regular(simconfig_path, MAX_CONFIG_BYTES)
    device_settings = _device_settings(config_bytes, backend_commit)
    # A bit plane's cell alphabet must match the device model that perturbs it.
    # Check every upstream layer, including wrappers that have no top-level
    # hardware_config of their own.
    for module in net.modules():
        hardware = getattr(module, "hardware_config", None)
        if hardware is not None:
            cell_bits = hardware.get("weight_bit") if isinstance(hardware, dict) else None
            if (type(cell_bits) is not int or not 1 <= cell_bits <= 16
                    or (1 << cell_bits) != device_settings["Device_Level"]):
                raise AccuracyError("network cell precision differs from SimConfig Device_Level")
    state = load_validated_state(net, safetensors_path)
    devices = {value.device for value in net.state_dict().values()}
    if len(devices) != 1:
        raise AccuracyError("trusted net must have state on exactly one device")
    device = next(iter(devices))
    injected_update = weight_update is not None
    if weight_update is None:
        # Trusted pinned installation only; no submitted import paths or constructors.
        from MNSIM.Accuracy_Model.Weight_update import weight_update
        _check_import_origin(backend_root, weight_update)
    modes = [(module, module.training) for module in net.modules()]
    correct = count = 0
    classes = None
    try:
        net.load_state_dict(state, strict=True)
        net.eval()
        with torch.inference_mode():
            bitweights = net.get_weights()
            signature = _bit_signature(bitweights)
            # Snapshot config bytes so validation and upstream parsing see one file.
            with tempfile.TemporaryDirectory(prefix="mnsim-accuracy-") as temporary:
                config_path = Path(temporary) / "SimConfig.ini"
                config_path.write_bytes(config_bytes)
                rng = np.random.get_state()
                try:
                    np.random.seed(settings["seed"])
                    bitweights = weight_update(str(config_path), bitweights,
                                               is_SAF=settings["is_SAF"],
                                               is_Variation=settings["is_Variation"],
                                               is_Rratio=settings["is_Rratio"])
                finally:
                    np.random.set_state(rng)
            if _bit_signature(bitweights) != signature:
                raise AccuracyError("weight_update changed bit-weight structure")
            for batch in heldout_loader:
                if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                    raise AccuracyError("heldout batch must contain images and labels")
                images, labels = batch
                if (not isinstance(images, torch.Tensor) or images.ndim < 2
                        or not images.is_floating_point() or not bool(torch.isfinite(images).all())
                        or not isinstance(labels, torch.Tensor) or labels.dtype != torch.int64
                        or labels.ndim != 1 or images.shape[0] != labels.shape[0]
                        or labels.numel() == 0):
                    raise AccuracyError("invalid/nonfinite heldout batch")
                size = labels.numel()
                if count + size > expected_count:
                    raise AccuracyError("heldout loader exceeds expected_count")
                logits = net.set_weights_forward(images.to(device), bitweights,
                                                  adc_action=settings["adc_action"])
                if (not isinstance(logits, torch.Tensor) or not logits.is_floating_point()
                        or logits.ndim != 2 or logits.shape[0] != size or logits.shape[1] < 2
                        or not bool(torch.isfinite(logits).all())):
                    raise AccuracyError("invalid/nonfinite MNSIM logits")
                if classes is not None and classes != logits.shape[1]:
                    raise AccuracyError("MNSIM class count changed between batches")
                classes = logits.shape[1]
                if not bool(((labels >= 0) & (labels < classes)).all()):
                    raise AccuracyError("heldout label outside output class range")
                correct += int((logits.argmax(dim=1).cpu() == labels.cpu()).sum().item())
                count += size
        if count != expected_count:
            raise AccuracyError(f"heldout sample count {count} differs from expected_count {expected_count}")
    finally:
        for module, training in modes:
            module.training = training
    return {"sample_count": count, "correct": correct, "accuracy": correct / count,
            "settings": {**settings, "device": device_settings,
                         "simconfig_sha256": hashlib.sha256(config_bytes).hexdigest()},
            "backend_commit": backend_commit,
            "backend_verification": provenance,
            "weight_update_source": "trusted_injected_callable" if injected_update else "verified_backend"}
