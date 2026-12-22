"""Trusted-container legality controls; never import AccelForge on the host.

Set MAPPING_LEGALITY_INSTANCE and MAPPING_LEGALITY_ARTIFACT to one exported
official instance and its canonical, independently replayed baseline artifact.
These tests validate inputs and run bounded official performance-model controls;
they do not run a mapper.
They remain skipped until a real trusted-container artifact is available.
"""
from copy import deepcopy
from contextlib import nullcontext
import os
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

ENVIRONMENT = Path(__file__).resolve().parents[1] / "environment"
sys.path.insert(0, str(ENVIRONMENT))


@unittest.skipUnless(os.environ.get("MAPPING_LEGALITY_INSTANCE") and
                     os.environ.get("MAPPING_LEGALITY_ARTIFACT"),
                     "Trusted official instance/artifact not supplied")
class OfficialLegalityControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import accelforge as af
        from hardware_legality import validate_pmappings
        from mapping_contract import parse_mapping, official_pmappings
        cls.af = af
        cls.validate = staticmethod(validate_pmappings)
        instance = Path(os.environ["MAPPING_LEGALITY_INSTANCE"])
        cls.instance = instance.resolve()
        cls.spec = af.Spec.from_yaml(instance / "architecture.yaml", instance / "workload.yaml",
                                    instance / "renames.yaml")
        text = Path(os.environ["MAPPING_LEGALITY_ARTIFACT"]).read_text()
        cls.tree = parse_mapping(text)
        cls.pmappings = official_pmappings(cls.tree, af)

    def matmul_path(self, pmappings):
        for path in pmappings:
            name = path.nodes[-1].einsum
            cur = self.spec._spec_eval_expressions(einsum_name=name)
            if len(cur.workload.einsums[name].tensor_names) == 3:
                return path
        self.fail("Trusted fixture must include a three-tensor Einsum")

    def test_official_canonical_mapping_passes(self):
        self.validate(self.spec, self.pmappings)

    def test_disabled_scalar_unit_is_rejected(self):
        paths = deepcopy(self.pmappings)
        path = self.matmul_path(paths)
        path.nodes = [node for node in path.nodes if not
                      (isinstance(node, self.af.mapping.Storage) and node.component == "Register")
                      and not (isinstance(node, self.af.mapping.Spatial) and node.component == "ProcessingElement")]
        path.nodes[-1].component = "ScalarUnit"
        with self.assertRaisesRegex(ValueError, "disabled"):
            self.validate(self.spec, paths)

    def test_missing_mandatory_local_storage_is_rejected(self):
        paths = deepcopy(self.pmappings)
        path = self.matmul_path(paths)
        path.nodes = [node for node in path.nodes if not
                      (isinstance(node, self.af.mapping.Storage) and node.component == "LocalBuffer")]
        with self.assertRaisesRegex(ValueError, "keep/back/may_keep"):
            self.validate(self.spec, paths)

    def test_persistent_flag_cannot_be_disabled(self):
        paths = deepcopy(self.pmappings)
        for path in paths:
            for node in path.nodes:
                if isinstance(node, self.af.mapping.Storage) and node.persistent:
                    node.persistent = False
                    with self.assertRaisesRegex(ValueError, "persistent"):
                        self.validate(self.spec, paths)
                    return
        self.fail("Trusted fixture must include persistent weights")

    def test_hardware_mutation_is_rejected(self):
        spec = deepcopy(self.spec)
        next(node for node in spec.arch.nodes if node.name == "GlobalBuffer").size = 1
        with self.assertRaisesRegex(ValueError, "pinned official TPU"):
            self.validate(spec, self.pmappings)

    def test_unknown_compute_component_is_candidate_error(self):
        paths = deepcopy(self.pmappings)
        paths[0].nodes[-1].component = "NotAHardwareComponent"
        with self.assertRaisesRegex(ValueError, "Unknown Compute"):
            self.validate(self.spec, paths)

    def bounds(self, einsum_name):
        from accelforge.frontend._workload_isl._symbolic import get_rank_variable_bounds
        cur = self.spec._spec_eval_expressions(einsum_name=einsum_name)
        return {str(rank): int(bound) for rank, bound in
                get_rank_variable_bounds(cur.workload, einsum_name).items()}

    def matmul_tree_path(self, tree):
        selected_name = self.matmul_path(self.pmappings).nodes[-1].einsum
        return next(path for path in tree["einsums"] if path["einsum"] == selected_name)

    def check_cli_official_invalid(self, tree, expected_reason=None):
        # JSON is a safe YAML subset, preserving the concrete public contract.
        evidence = os.environ.get("MAPPING_CONTROL_EVIDENCE")
        if evidence:
            evidence = Path(evidence)
            evidence.mkdir(parents=True, exist_ok=True)
            context = nullcontext(tempfile.mkdtemp(prefix=self._testMethodName + "-", dir=evidence))
        else:
            context = tempfile.TemporaryDirectory(prefix="mapping-invalid-control-")
        with context as temporary:
            root = Path(temporary)
            candidate, result = root / "mapping.yaml", root / "result.json"
            candidate.write_text(json.dumps({"mapping": tree}))
            with (root / "stdout.txt").open("w") as stdout, (root / "stderr.txt").open("w") as stderr:
                process = subprocess.run(
                    [sys.executable, str(ENVIRONMENT / "evaluate.py"),
                     "--instance", str(self.instance), "--mapping", str(candidate),
                     "--result", str(result)], stdout=stdout, stderr=stderr, text=True, timeout=120,
                )
            diagnostic = (root / "stdout.txt").read_text() + (root / "stderr.txt").read_text()
            self.assertTrue(result.is_file(), diagnostic[-4000:])
            payload = json.loads(result.read_text())
            self.assertEqual(process.returncode, 1, payload)
            self.assertFalse(payload["valid"])
            self.assertFalse(payload.get("infrastructure_error", False), payload)
            self.assertEqual(payload["error_type"], "InvalidMappingError", payload)
            if expected_reason:
                self.assertIn(expected_reason, result.with_suffix(".traceback.txt").read_text())

    def test_cli_missing_unit_loops_are_not_infrastructure_failure(self):
        tree = deepcopy(self.tree)
        path = self.matmul_tree_path(tree)
        path["nodes"] = [node for node in path["nodes"]
                         if node["type"] not in {"Temporal", "Spatial"}]
        self.check_cli_official_invalid(tree)

    def test_cli_register_overcapacity_is_not_infrastructure_failure(self):
        tree = deepcopy(self.tree)
        path = self.matmul_tree_path(tree)
        storages = [node for node in path["nodes"] if node["type"] == "Storage"]
        compute = path["nodes"][-1]
        # Storage denotes a reuse point; the official reservation calculation
        # can lower non-backing allocations through loops until reuse begins.
        # Put a non-weight rank first, forcing the full weight tile to remain
        # live instead of being streamed one element at a time.
        register = next(node for node in storages if node["component"] == "Register")
        cur = self.spec._spec_eval_expressions(einsum_name=path["einsum"])
        relevant = set(cur.workload.einsums[path["einsum"]].tensor2directly_indexing_rank_variables[register["tensors"][0]])
        bounds = self.bounds(path["einsum"])
        reuse_rank = next(rank for rank, bound in bounds.items() if rank not in relevant and bound > 1)
        ranks = [reuse_rank] + [rank for rank in bounds if rank != reuse_rank]
        path["nodes"] = storages + [
            {"type": "Temporal", "rank_variable": rank, "tile_shape": 1}
            for rank in ranks
        ] + [compute]
        self.check_cli_official_invalid(tree, "bits of Register")

    def test_cli_spatial_overfanout_is_not_infrastructure_failure(self):
        tree = deepcopy(self.tree)
        selected = None
        for candidate in tree["einsums"]:
            if candidate["nodes"][-1]["component"] != "MAC":
                continue
            cur = self.spec._spec_eval_expressions(einsum_name=candidate["einsum"])
            flattened = cur._get_flattened_architecture(compute_node="MAC")
            pe = next(node for node in flattened if node.name == "ProcessingElement")
            dimension = next(dim for dim in pe.spatial if dim.name == "reuse_input")
            forbidden = set(dimension.reuse.rank_variables)
            rank = next((rank for rank, bound in self.bounds(candidate["einsum"]).items()
                         if rank not in forbidden and bound > dimension.fanout), None)
            if rank is not None:
                selected = candidate, rank
                break
        self.assertIsNotNone(selected, "Trusted fixture must have a large output-rank matmul")
        path, rank = selected
        storages = [node for node in path["nodes"] if node["type"] == "Storage"]
        register = next(i for i, node in enumerate(storages) if node["component"] == "Register")
        spatial = {"type": "Spatial", "component": "ProcessingElement", "name": "reuse_input",
                   "rank_variable": rank, "tile_shape": 1}
        path["nodes"] = storages[:register] + [spatial] + storages[register:] + [
            {"type": "Temporal", "rank_variable": item, "tile_shape": 1}
            for item in self.bounds(path["einsum"])
        ] + [path["nodes"][-1]]
        self.check_cli_official_invalid(tree, "spatial instances")


if __name__ == "__main__":
    unittest.main()
