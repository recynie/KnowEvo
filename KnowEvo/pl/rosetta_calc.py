import os
import hashlib
import logging
from pathlib import Path

import torch
from transformers import AutoTokenizer, EsmForProteinFolding
from transformers.models.esm.openfold_utils.protein import to_pdb, Protein as OFProtein
from transformers.models.esm.openfold_utils.feats import atom14_to_atom37
import pyrosetta
import time
from pyrosetta.rosetta.core.scoring import ScoreType
import threading
import uuid

pyrosetta.init("-mute all")
pyrosetta.print = lambda *a, **k: None
MODEL_LOAD_LOCK = threading.Lock()
NAMESPACE_UUID = uuid.UUID("0a1cb6ee-9d21-575c-abfc-0254a0704aac")
logger = logging.getLogger(__name__)

from .config import Config


def _sequence_hash(sequence: str) -> str:
    return hashlib.sha256(str(sequence or "").encode("utf-8")).hexdigest()


class StabilityRewardCalculator:
    def __init__(self, protein_model_path="facebook/esmfold_v1", device="cuda"):
        self.device = torch.device(device)
        self.model_local_path = Path(
            Config["rosetta_calc"]["model_local_path"]
        ).expanduser()
        self.protein_model = self._load_protein_model(protein_model_path)
        self.cached_structures = {}
        self.cached_energy_results = {}
        self.tokenizer = self._load_tokenizer(protein_model_path)

    def _load_protein_model(self, model_path):
        """Load ESMFold model for structure prediction"""
        start_time = time.time()
        local_path = self.model_local_path
        load_kwargs = {}
        if self.device.type == "cuda":
            load_kwargs["torch_dtype"] = torch.bfloat16
        with MODEL_LOAD_LOCK:
            try:
                model = EsmForProteinFolding.from_pretrained(local_path, **load_kwargs)
            except (OSError, ValueError):
                model = EsmForProteinFolding.from_pretrained(model_path, **load_kwargs)
                local_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(local_path)
            model = model.to(device=self.device)
        logger.info("ESM loading took %.2f seconds", time.time() - start_time)
        return model

    def _load_tokenizer(self, model_path):
        with MODEL_LOAD_LOCK:
            try:
                return AutoTokenizer.from_pretrained(self.model_local_path)
            except (OSError, ValueError):
                tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model_local_path.parent.mkdir(parents=True, exist_ok=True)
                tokenizer.save_pretrained(self.model_local_path)
                return tokenizer

    def predict_structure(self, sequence, uniprot_id=None):
        """Predict protein structure using ESMFold"""
        cached_path = self.cached_structures.get(sequence)
        if cached_path and os.path.exists(cached_path):
            return cached_path
        if cached_path:
            self.cached_structures.pop(sequence, None)
        tokenized_input = self.tokenizer(
            [sequence], return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(self.device)

        with torch.no_grad():
            output = self.protein_model(tokenized_input)

        seq_uuid = uuid.uuid5(namespace=NAMESPACE_UUID, name=sequence)
        pdb_file: str = self.convert_outputs_to_pdb(output, seq_uuid, uniprot_id)

        self.cached_structures[sequence] = pdb_file
        return pdb_file

    def _build_structure_payload(self, sequence: str, pdb_file_path: str) -> dict:
        with open(pdb_file_path, "r", encoding="utf-8") as handle:
            pdb_text = handle.read()
        return {
            "format": "pdb",
            "pdb_text": pdb_text,
            "source": "esmfold",
            "sequence_hash": _sequence_hash(sequence),
        }

    def _cleanup_cached_pdb(self, sequence: str, pdb_file_path: str | None) -> None:
        if not pdb_file_path:
            return
        try:
            if os.path.exists(pdb_file_path):
                os.remove(pdb_file_path)
        finally:
            if self.cached_structures.get(sequence) == pdb_file_path:
                self.cached_structures.pop(sequence, None)

    def convert_outputs_to_pdb(
        self, outputs, seq_uuid: uuid.UUID | None = None, uniprot_id: str | None = None
    ) -> list[str]:
        final_atom_positions = atom14_to_atom37(outputs["positions"][-1], outputs)
        outputs_numpy = {}
        for k, v in outputs.items():
            if isinstance(v, torch.Tensor):
                # NumPy does not support bfloat16.
                if v.dtype == torch.bfloat16:
                    outputs_numpy[k] = v.to("cpu").float().numpy()
                else:
                    outputs_numpy[k] = v.to("cpu").numpy()
            else:
                outputs_numpy[k] = v
        outputs = outputs_numpy

        final_atom_positions = final_atom_positions.cpu().numpy()
        final_atom_mask = outputs["atom37_atom_exists"]
        pdbs = []

        for i in range(outputs["aatype"].shape[0]):
            aa = outputs["aatype"][i]
            pred_pos = final_atom_positions[i]
            mask = final_atom_mask[i]
            resid = outputs["residue_index"][i] + 1
            pred = OFProtein(
                aatype=aa,
                atom_positions=pred_pos,
                atom_mask=mask,
                residue_index=resid,
                b_factors=outputs["plddt"][i],
                chain_index=outputs["chain_index"][i]
                if "chain_index" in outputs
                else None,
            )
            pdbs.append(to_pdb(pred))

        output_dir = Config["rosetta_calc"]["cache_dir"]
        os.makedirs(output_dir, exist_ok=True)

        pdb_files = []
        for i, pdb in enumerate(pdbs):
            if uniprot_id:
                pdb_path = os.path.join(output_dir, f"{uniprot_id}.pdb")
            else:
                pdb_path = os.path.join(output_dir, f"{seq_uuid or uuid.uuid4()}.pdb")
            with open(pdb_path, "w") as f:
                f.write(pdb)
            pdb_files.append(pdb_path)
        return pdb_files[0]

    def calculate_stability(self, sequence, pdb_file_path=None) -> float:
        """Calculate Rosetta stability score after side-chain repacking and minimization."""
        if pdb_file_path is None:
            pdb_file = self.predict_structure(sequence)
        else:
            pdb_file = pdb_file_path

        pose = pyrosetta.pose_from_pdb(pdb_file)

        scorefxn = pyrosetta.get_fa_scorefxn()
        task = pyrosetta.standard_packer_task(pose)
        task.restrict_to_repacking()

        packer = pyrosetta.rosetta.protocols.minimization_packing.PackRotamersMover(
            scorefxn, task
        )
        packer.apply(pose)

        min_mover = pyrosetta.rosetta.protocols.minimization_packing.MinMover()
        min_mover.score_function(scorefxn)
        min_mover.apply(pose)
        stability_score = scorefxn(pose)
        return stability_score

    @staticmethod
    def _get_energy_details(pose, scorefxn):
        """Return total and per-residue energy breakdowns for non-zero weighted ScoreTypes."""
        scorefxn(pose)
        energies = pose.energies()

        weighted_score_types = []
        for i in range(1, int(ScoreType.total_score) + 1):
            st = ScoreType(i)
            if scorefxn.weights()[st] != 0.0:
                weighted_score_types.append(st)

        total_scores = {
            st.name: energies.total_energies()[st] for st in weighted_score_types
        }

        per_residue_details = {}
        for i in range(1, pose.total_residue() + 1):
            residue_scores = {
                st.name: energies.residue_total_energies(i)[st]
                for st in weighted_score_types
            }
            per_residue_details[f"Residue_{i}"] = residue_scores

        return total_scores, per_residue_details

    def calculate_energies(
        self, sequence, pdb_file_path=None, return_structure: bool = False
    ):
        """Optimize structure and return stability score, total energies, and per-residue energies."""
        cached_result = self.cached_energy_results.get(sequence)
        should_cleanup_pdb = False
        structure_payload = None
        pdb_file = None

        if return_structure:
            if pdb_file_path is None:
                pdb_file = self.predict_structure(sequence)
                should_cleanup_pdb = bool(Config["rosetta_calc"]["remove_cache"])
            else:
                pdb_file = pdb_file_path
            structure_payload = self._build_structure_payload(sequence, pdb_file)

        if cached_result is not None:
            result = dict(cached_result)
            if return_structure:
                result["structure"] = structure_payload
                if should_cleanup_pdb:
                    self._cleanup_cached_pdb(sequence, pdb_file)
            return result

        if pdb_file is None:
            if pdb_file_path is None:
                pdb_file = self.predict_structure(sequence)
                should_cleanup_pdb = bool(Config["rosetta_calc"]["remove_cache"])
            else:
                pdb_file = pdb_file_path

        pose = pyrosetta.pose_from_pdb(pdb_file)

        scorefxn = pyrosetta.get_fa_scorefxn()
        task = pyrosetta.standard_packer_task(pose)
        task.restrict_to_repacking()

        packer = pyrosetta.rosetta.protocols.minimization_packing.PackRotamersMover(
            scorefxn, task
        )
        packer.apply(pose)

        min_mover = pyrosetta.rosetta.protocols.minimization_packing.MinMover()
        min_mover.score_function(scorefxn)
        min_mover.apply(pose)
        totals, per_residue = self._get_energy_details(pose, scorefxn)
        stability_score = scorefxn(pose)
        result = dict(
            stability_score=stability_score, totals=totals, per_residue=per_residue
        )
        self.cached_energy_results[sequence] = dict(result)
        if return_structure:
            result["structure"] = structure_payload
        if should_cleanup_pdb:
            self._cleanup_cached_pdb(sequence, pdb_file)
        return result
