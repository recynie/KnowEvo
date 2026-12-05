from __future__ import annotations

from .pocketflow import Node,AsyncFlow
from .nodes import *
from dataclasses import asdict, is_dataclass
import logging
import random
import copy

logger = logging.getLogger(__name__)

energy_terms = {
    '_default': {'mu': 0.0, 'sigma': 0.0},
    'fa_atr': {'mu': 0.0, 'sigma': 5.0},
    'fa_sol': {'mu': 0.0, 'sigma': 4.0},
    'fa_elec': {'mu': 0.0, 'sigma': 3.0},
    'fa_rep': {'mu': 0.0, 'sigma': 2.5},
    'hbond_sr_bb': {'mu': 0.0, 'sigma': 2.0},
    'hbond_lr_bb': {'mu': 0.0, 'sigma': 2.0},
    'ref': {'mu': 0.0, 'sigma': 2.0},
    'fa_dun': {'mu': 0.0, 'sigma': 1.5},
    'p_aa_pp': {'mu': 0.0, 'sigma': 1.0},
    'rama_prepro': {'mu': 0.0, 'sigma': 1.0},
    'omega': {'mu': 0.0, 'sigma': 0.5},
    'dslf_fa13': {'mu': 0.0, 'sigma': 0.2},
}

NOISE_CONFIG = {
    'energy_terms': energy_terms,
    'enable_energy_terms': False,
    'stability': {
        'ori_stability_score': {'mu': 0.0, 'sigma': 100},
        'mod_stability_score': {'mu': 0.0, 'sigma': 100},
        'ddg': {'mu': 0.0, 'sigma': 100},
        'apply_to_decision': False,
    },
    'enable_stability': False,
}

def _gaussian_noise(val, mu: float, sigma: float):
    if val is None:
        return None
    if sigma == 0.0 and mu == 0.0:
        return val
    return val + random.gauss(mu, sigma)

def _get_term_noise(short_key: str):
    cfg = NOISE_CONFIG.get('energy_terms', {})
    return cfg.get(short_key, cfg.get('_default', {'mu': 0.0, 'sigma': 0.0}))

def apply_noise_to_energy_profile(energy_profile: dict, context_idx: int):
    if not NOISE_CONFIG.get('enable_energy_terms', True):
        return energy_profile
    if not energy_profile:
        return energy_profile
    noisy = copy.deepcopy(energy_profile)

    ori = energy_profile.get('ori_profile_totals') or {}
    mod = energy_profile.get('mod_profile_totals') or {}
    ori_noisy = noisy.setdefault('ori_profile_totals', {})
    mod_noisy = noisy.setdefault('mod_profile_totals', {})

    all_keys = set(ori.keys()) | set(mod.keys())

    for k in all_keys:
        params = _get_term_noise(k)
        o_before = ori.get(k)
        m_before = mod.get(k)
        o_after = _gaussian_noise(o_before, params.get('mu', 0.0), params.get('sigma', 0.0))
        m_after = _gaussian_noise(m_before, params.get('mu', 0.0), params.get('sigma', 0.0))
        if o_before is not None:
            ori_noisy[k] = o_after
        if m_before is not None:
            mod_noisy[k] = m_after
        if (o_before is not None) or (m_before is not None):
            logger.debug(
                f"[noise][ctx={context_idx}] energy term '{k}':"
                f" ori {o_before} -> {o_after}, mod {m_before} -> {m_after}"
            )

    return noisy

def apply_noise_to_stability(stability: dict, context_idx: int):
    if not NOISE_CONFIG.get('enable_stability', True):
        return stability
    if not stability:
        return stability
    noisy = copy.deepcopy(stability)
    stab_cfg = NOISE_CONFIG.get('stability', {})

    for key in ('ori_stability_score', 'mod_stability_score', 'ddg'):
        if key in stability:
            before = stability.get(key)
            params = stab_cfg.get(key, {'mu': 0.0, 'sigma': 0.0})
            after = _gaussian_noise(before, params.get('mu', 0.0), params.get('sigma', 0.0))
            noisy[key] = after
            logger.debug(f"[noise][ctx={context_idx}] stability '{key}': {before} -> {after}")

    return noisy

SCORE_TERMS = {
    "fa_atr": "Lennard-Jones attractive (van der Waals attraction)",
    "fa_rep": "Lennard-Jones repulsive (van der Waals repulsion)",
    "fa_sol": "Solvation energy (Lazaridis–Karplus solvation)",
    "fa_intra_rep": "Intra-residue Lennard-Jones repulsion",
    "fa_intra_sol_xover4": "Intra-residue solvation (within 4 bonds)",
    "lk_ball_wtd": "Orientation-dependent solvation (LK-ball weighted)",
    "fa_elec": "Coulombic electrostatics",
    "pro_close": "Proline ring closure energy",
    "hbond_sr_bb": "Short-range backbone–backbone hydrogen bond",
    "hbond_lr_bb": "Long-range backbone–backbone hydrogen bond",
    "hbond_bb_sc": "Backbone–sidechain hydrogen bond",
    "hbond_sc": "Sidechain–sidechain hydrogen bond",
    "dslf_fa13": "Disulfide bond energy (full-atom 2013)",
    "omega": "Peptide bond torsion (omega dihedral planarity)",
    "fa_dun": "Sidechain rotamer probability (Dunbrack library)",
    "p_aa_pp": "Amino acid phi/psi torsional preference",
    "yhh_planarity": "Aromatic ring planarity (Tyr/His/Trp)",
    "ref": "Amino acid reference energy",
    "rama_prepro": "Ramachandran preference for pre-proline residues"
}


def _serialize_reward_result_payload(reward_result):
    if reward_result is None:
        return None
    if is_dataclass(reward_result):
        return asdict(reward_result)
    if isinstance(reward_result, dict):
        return copy.deepcopy(reward_result)
    return None


def _serialize_task_evaluation_payload(task_evaluation):
    if task_evaluation is None:
        return None
    if is_dataclass(task_evaluation):
        return asdict(task_evaluation)
    if isinstance(task_evaluation, dict):
        return copy.deepcopy(task_evaluation)
    return None


def _lookup_task_bool(payload: dict | None, keys: tuple[str, ...]) -> bool | None:
    if not isinstance(payload, dict):
        return None
    lookup = [payload]
    comparison = payload.get("comparison")
    if isinstance(comparison, dict):
        lookup.append(comparison)
    for container in lookup:
        for key in keys:
            value = container.get(key)
            if isinstance(value, bool):
                return value
    return None


def _lookup_task_number(payload: dict | None, keys: tuple[str, ...]) -> float | None:
    if not isinstance(payload, dict):
        return None
    lookup = [payload]
    comparison = payload.get("comparison")
    if isinstance(comparison, dict):
        lookup.append(comparison)
    for container in lookup:
        for key in keys:
            value = container.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    return None


def _normalize_task_feedback_items_payload(
    task_feedback_items,
    *,
    task_evaluation: dict | None = None,
) -> list[dict]:
    raw_items = task_feedback_items
    if raw_items is None and isinstance(task_evaluation, dict):
        raw_items = task_evaluation.get("feedback_items")
    if raw_items is None:
        return []
    if not isinstance(raw_items, list):
        raw_items = [raw_items]
    items: list[dict] = []
    for item in raw_items:
        if is_dataclass(item):
            items.append(asdict(item))
        elif isinstance(item, dict):
            items.append(copy.deepcopy(item))
        else:
            items.append({"value": item})
    return items


def _serialize_evaluation_payload(evaluation):
    if evaluation is None:
        return None
    if is_dataclass(evaluation):
        return asdict(evaluation)
    if isinstance(evaluation, dict):
        return copy.deepcopy(evaluation)
    return None


def _reward_summary_text(*, evaluation=None, task_evaluation=None, reward_result=None, evaluation_summary=None, reward_summary=None) -> str:
    payload = _serialize_evaluation_payload(evaluation)
    if isinstance(payload, dict):
        summary = payload.get("summary")
        if isinstance(summary, str) and summary.strip():
            return summary
    payload = _serialize_task_evaluation_payload(task_evaluation)
    if isinstance(payload, dict):
        summary = payload.get("summary")
        if isinstance(summary, str) and summary.strip():
            return summary
    payload = _serialize_reward_result_payload(reward_result)
    if isinstance(payload, dict):
        summary = payload.get("natural_language_summary")
        if isinstance(summary, str) and summary.strip():
            return summary
    if isinstance(evaluation_summary, str) and evaluation_summary.strip():
        return evaluation_summary
    if isinstance(reward_summary, str) and reward_summary.strip():
        return reward_summary
    return ""


def _build_evaluation_payload(
    *,
    evaluation=None,
    task_evaluation=None,
    reward_result=None,
    task_feedback_items=None,
    task_type: str | None = None,
    reward_backend: str | None = None,
) -> dict:
    existing = _serialize_evaluation_payload(evaluation)
    if isinstance(existing, dict) and existing:
        return existing
    task_payload = _serialize_task_evaluation_payload(task_evaluation) or {}
    reward_payload = _serialize_reward_result_payload(reward_result) or {}
    success = _lookup_task_bool(task_payload, ("success", "is_improved", "improved"))
    valid = _lookup_task_bool(task_payload, ("valid", "is_valid"))
    score_delta = _lookup_task_number(task_payload, ("score_delta", "delta", "raw_delta", "ddg"))
    if score_delta is None:
        score_delta = _lookup_task_number(reward_payload, ("score_delta", "delta", "raw_delta", "ddg"))
    normalized_score_gain = _lookup_task_number(
        task_payload,
        ("normalized_score_gain", "normalized_delta", "relative_improvement"),
    )
    if normalized_score_gain is None:
        normalized_score_gain = _lookup_task_number(reward_payload, ("normalized_score_gain",))
    return {
        "task_type": str(
            task_payload.get("task_type")
            or task_type
            or reward_backend
            or reward_payload.get("backend_name")
            or ""
        ).strip(),
        "reward_backend": str(reward_backend or reward_payload.get("backend_name") or "").strip(),
        "success": success,
        "valid": valid,
        "state": (
            "invalid"
            if valid is False
            else "success"
            if success is True
            else "not_improved"
            if success is False
            else "unknown"
        ),
        "summary": _reward_summary_text(
            task_evaluation=task_payload,
            reward_result=reward_payload,
        ),
        "score_delta": score_delta,
        "normalized_score_gain": normalized_score_gain,
        "task_feedback_items": _normalize_task_feedback_items_payload(
            task_feedback_items,
            task_evaluation=task_payload,
        ),
    }


def _evaluation_signal_from_payload(
    *,
    evaluation: dict | None,
    objective: dict | None = None,
) -> float | None:
    if not isinstance(evaluation, dict):
        return None
    normalized_score_gain = evaluation.get("normalized_score_gain")
    if isinstance(normalized_score_gain, (int, float)):
        return float(normalized_score_gain)
    score_delta = evaluation.get("score_delta")
    if not isinstance(score_delta, (int, float)):
        return None
    score_direction = str((objective or {}).get("score_direction") or "").strip().lower()
    if score_direction in {"minimize", "decrease", "lower", "negative"}:
        return -float(score_delta)
    if score_direction in {"maximize", "increase", "higher", "positive"}:
        return float(score_delta)
    improvement_if = str((objective or {}).get("improvement_if") or "").strip().lower()
    if improvement_if in {"negative", "decrease", "minimize", "lower"}:
        return -float(score_delta)
    return float(score_delta)


def _task_evaluation_is_valid(payload: dict | None) -> bool:
    return bool(isinstance(payload, dict) and payload.get("valid"))


def _task_evaluation_is_success(payload: dict | None) -> bool:
    return bool(_task_evaluation_is_valid(payload) and payload.get("success"))


def _task_evaluation_is_explicit_invalid(payload: dict | None) -> bool:
    return bool(isinstance(payload, dict) and payload.get("valid") is False)

class MultiHopFlow(AsyncFlow):

    def __init__(self, num_hop, generator_mode=None):
        del generator_mode
        self.num_hop = num_hop
        MAX_RETRIES = 1
        WAIT=2
        prepare_node = PrepareGeneratorInput(max_retries=MAX_RETRIES, wait=WAIT)
        prepare_structure_node = PrepareWildTypeStructure(max_retries=MAX_RETRIES, wait=WAIT)
        request_mutations_node = RequestMutationsFromProgram(max_retries=MAX_RETRIES, wait=WAIT)
        apply_mutations_node = ApplyMutations(max_retries=MAX_RETRIES, wait=WAIT)
        calculate_scores_node = CalculateStabilityScores(max_retries=MAX_RETRIES, wait=WAIT)
        prepare_node >> prepare_structure_node
        prepare_structure_node >> request_mutations_node

        request_mutations_node  >> apply_mutations_node
        apply_mutations_node  >> calculate_scores_node
        from functools import reduce
        multihop_flow_list=[AsyncFlowWithResult(start=prepare_node) for _ in range(self.num_hop)]
        reduce(
                lambda a,b: a-"task_not_improved">>b,
                multihop_flow_list
            )
        super().__init__(start=multihop_flow_list[0])
    def _get_feedback_info(self,node_traj:dict)->dict:
            # Energy feedback is already noise-adjusted upstream; only rename keys for readability.
            task_artifacts = copy.deepcopy(node_traj.get('task_artifacts') or {})
            energy_profile = task_artifacts.get('energy_profile') or node_traj.get('energy_profile') or {}
            ori_totals = energy_profile.get('ori_profile_totals') or {}
            mod_totals = energy_profile.get('mod_profile_totals') or {}
            converted_ori_details= {
                    full_name: ori_totals.get(short_key)
                    for short_key, full_name in SCORE_TERMS.items()
                    if short_key in ori_totals
                }
            converted_mod_details = {
                    full_name: mod_totals.get(short_key)
                    for short_key, full_name in SCORE_TERMS.items()
                    if short_key in mod_totals
                }
            stability_results = node_traj.get('stability_results') or {}
            evaluation = _build_evaluation_payload(
                evaluation=node_traj.get('evaluation'),
                task_evaluation=node_traj.get('task_evaluation'),
                reward_result=node_traj.get('reward_result'),
                task_feedback_items=node_traj.get('task_feedback_items'),
                task_type=node_traj.get('task_type'),
                reward_backend=node_traj.get('reward_backend'),
            )
            reward_result = _serialize_reward_result_payload(node_traj.get('reward_result'))
            task_evaluation = _serialize_task_evaluation_payload(node_traj.get('task_evaluation'))
            reward_summary = _reward_summary_text(
                evaluation=evaluation,
                task_evaluation=task_evaluation,
                reward_result=reward_result,
                evaluation_summary=node_traj.get('evaluation_summary'),
                reward_summary=node_traj.get('reward_summary'),
            )
            ori_stability = stability_results.get('ori_stability_score')
            mod_stability = stability_results.get('mod_stability_score')
            ddg = evaluation.get('score_delta')
            if not isinstance(ddg, (int, float)):
                ddg = stability_results.get('ddg')
            success_record = ''
            for mu in node_traj.get('applied_mutation_json',[]):
                if mu.get('type') == 'SUB':
                    pos = mu['parameters']['pos']
                    from_aa = mu['parameters']['from']
                    to_aa = mu['parameters']['to']
                    success_record += f"  - Substitution at position {pos}: {from_aa} -> {to_aa}\n"
                elif mu.get('type') == 'DEL':
                    start = mu['parameters']['start']
                    end = mu['parameters']['end']
                    success_record += f"  - Deletion from position {start} to {end}\n"
                elif mu.get('type') == 'INS':
                    pos = mu['parameters']['pos']
                    seq = mu['parameters']['seq']
                    success_record += f"  - Insertion at position {pos}: {seq}\n"
            return {
                'converted_ori_details': converted_ori_details,
                'converted_mod_details': converted_mod_details,
                'ori_stability': ori_stability,
                'mod_stability': mod_stability,
                'ddg': ddg,
                'success_record': success_record,
                'evaluation': evaluation,
                'reward_result': reward_result,
                'task_evaluation': task_evaluation,
                'reward_summary': reward_summary,
            }
        
    async def post_async(self, shared,p,o):
        results = shared.get('results', {}) 
        shared.setdefault('feedback_dataset', {})
        for (idx, res) in results.items():
            if res.get('mutations') == [] or not res.get('mutations')  :
                feedback = "No mutations were proposed in this hop, so no task improvement could be achieved."
                item = {
                    "Inputs": res['base_prompt'],
                    "Generated Outputs": res['lm_responses'].get('generation', ''),
                    "Feedback": feedback,
                    "result": res,
                    "context": shared['context'],
                    "is_successful": False
                }
                shared['feedback_dataset'][idx] = item
                continue
            try:
                current_info = self._get_feedback_info(res)
                feedback = current_info['reward_summary'] or (
                    "Reward evaluation did not produce a natural-language summary."
                )
                task_evaluation = current_info.get('task_evaluation') or {}
                if (
                    task_evaluation.get('task_type') == 'stability'
                    and current_info['converted_ori_details']
                    and current_info['converted_mod_details']
                ):
                    feedback += f"""

DETAILS:
successfully applied mutations: {current_info['success_record']}\n
stability score before mutation: {current_info['ori_stability']}\n
stability score after mutation: {current_info['mod_stability']}\n
stability score details:
before:
'''{current_info['converted_ori_details']}'''\n
after: {current_info['converted_mod_details']}\n
"""
                item = {
                    "Inputs": res['base_prompt'],
                    "Generated Outputs": res['lm_responses'].get('generation', ''),
                    "Feedback": feedback,
                    "result": res,
                    "context": shared['context'],
                    "is_successful": _task_evaluation_is_success(task_evaluation)
                }
                shared['feedback_dataset'][idx] = item
            except Exception as e:
                feedback = "No mutations were proposed in this hop, so no task improvement could be achieved."
                item = {
                    "Inputs": res['base_prompt'],
                    "Generated Outputs": res['lm_responses'].get('generation', ''),
                    "Feedback": feedback,
                    "result": res,
                    "context": shared['context'],
                    "is_successful": False
                }
                shared['feedback_dataset'][idx] = item
                continue
        return await super().post_async(shared,p,o)
class SingleHopFlow(AsyncFlow):
    """Run a single mutation proposal and evaluation hop."""
    def __init__(self, generator_mode=None):
        del generator_mode
        MAX_RETRIES = 1
        WAIT=2
        prepare_node = PrepareGeneratorInput(max_retries=MAX_RETRIES, wait=WAIT)
        prepare_structure_node = PrepareWildTypeStructure(max_retries=MAX_RETRIES, wait=WAIT)
        request_mutations_node = RequestMutationsFromProgram(max_retries=MAX_RETRIES, wait=WAIT)
        apply_mutations_node = ApplyMutations(max_retries=MAX_RETRIES, wait=WAIT)
        calculate_scores_node = CalculateStabilityScores(max_retries=MAX_RETRIES, wait=WAIT)
        prepare_node >> prepare_structure_node
        prepare_structure_node >> request_mutations_node

        request_mutations_node  >> apply_mutations_node
        apply_mutations_node  >> calculate_scores_node
        super().__init__(start=prepare_node)
    async def post_async(self, shared,p,o):
        if shared['mutations'] == []:
            return "task_not_improved"
        evaluation = _build_evaluation_payload(
            evaluation=shared.get('evaluation'),
            task_evaluation=shared.get('task_evaluation'),
            reward_result=shared.get('reward_result'),
            task_feedback_items=shared.get('task_feedback_items'),
            task_type=shared.get('task_type'),
            reward_backend=shared.get('reward_backend'),
        )
        if _task_evaluation_is_valid(evaluation):
            return "task_improved" if evaluation.get('success') else "task_not_improved"
        if _task_evaluation_is_explicit_invalid(evaluation):
            return "error_calculation_failed"
        return "error_calculation_failed"

class AsyncFlowWithResult(AsyncFlow):
    def __init__(self, start = None):
        super().__init__(start)
    async def prep_async(self, shared):
        ''' Add history information from previous results if available '''
        previous_results = shared.get('results', None)
        history_information=[]
        if previous_results:
            for previous_result in previous_results.values():
                mutations=previous_result.get('applied_mutation_json',None)
                stability_results=previous_result.get('stability_results',None)
                resp = previous_result['lm_responses']['generation']
                referred_blocks = previous_result.get('referred_blocks', set())
                history_information.append({
                    'hop_index': previous_result.get('current_context_idx'),
                    'program_id': previous_result.get('program_id'),
                    'resp' : resp,
                    'mutations': mutations,
                    'proposed_mutations': previous_result.get('mutations'),
                    'applied_mutations': previous_result.get('applied_mutation_json'),
                    'evaluation': _serialize_evaluation_payload(previous_result.get('evaluation')),
                    'evaluation_signal': previous_result.get('evaluation_signal'),
                    'evaluation_summary': previous_result.get('evaluation_summary'),
                    'task_feedback_items': copy.deepcopy(previous_result.get('task_feedback_items') or []),
                    'backend_extensions': copy.deepcopy(previous_result.get('backend_extensions') or {}),
                    'task_artifacts': copy.deepcopy(previous_result.get('task_artifacts') or {}),
                    'stability_results': stability_results,
                    'energy_profile': previous_result.get('energy_profile'),
                    'referred_blocks': referred_blocks,
                    'selected_block_nodes': previous_result.get('selected_block_nodes') or [],
                    'activated_blocks': previous_result.get('activated_blocks') or [],
                    'block_execution_trace': previous_result.get('block_execution_trace') or [],
                    'task_evaluation': _serialize_task_evaluation_payload(previous_result.get('task_evaluation')),
                    'reward_result': _serialize_reward_result_payload(previous_result.get('reward_result')),
                    'reward_summary': previous_result.get('reward_summary'),
                    'notes': previous_result.get('generator_notes'),
                    'error': previous_result.get('generator_error'),
                })
        shared['history_mut_info'] = history_information
        shared.setdefault('current_context_idx',-1)
        shared['current_context_idx'] += 1
        return await super().prep_async(shared)
    async def post_async(self, shared,p,o):
        ctx_idx = shared.get('current_context_idx', -1)
        energy_profile_raw = shared.get('energy_profile', None)
        stability_raw = shared.get('stability_results', None)
        evaluation = _build_evaluation_payload(
            evaluation=shared.get('evaluation'),
            task_evaluation=shared.get('task_evaluation'),
            reward_result=shared.get('reward_result'),
            task_feedback_items=shared.get('task_feedback_items'),
            task_type=shared.get('task_type'),
            reward_backend=shared.get('reward_backend'),
        )
        task_evaluation = _serialize_task_evaluation_payload(shared.get('task_evaluation'))
        reward_result = _serialize_reward_result_payload(shared.get('reward_result'))
        reward_summary = _reward_summary_text(
            evaluation=evaluation,
            task_evaluation=task_evaluation,
            reward_result=reward_result,
            evaluation_summary=shared.get('evaluation_summary'),
            reward_summary=shared.get('reward_summary'),
        )

        energy_profile_noisy = apply_noise_to_energy_profile(energy_profile_raw, ctx_idx) if energy_profile_raw else None
        stability_noisy = apply_noise_to_stability(stability_raw, ctx_idx) if stability_raw else None
        task_artifacts = copy.deepcopy(shared.get('task_artifacts') or {})
        if energy_profile_noisy is not None:
            task_artifacts['energy_profile'] = energy_profile_noisy

        res_info = {
            'protein_data': shared['protein_data'],
            'seq': shared['seq'],
            'modified_seq': shared.get('modified_seq', None),
            'mutations': shared.get('mutations', None),
            'program_id': shared.get('program_id'),
            'mutation_err_info': shared.get('mutation_err_info', None),
            'mutation_warning_info': shared.get('mutation_warning_info', None),
            'energy_profile': energy_profile_noisy,
            'general_information': shared.get('general_information', None),
            'history_mut_info': shared.get('history_mut_info', None),
            'proposed_instruction': shared.get('proposed_instruction', None),
            'current_context_idx': shared['current_context_idx'],
            'base_prompt': shared.get('base_prompt', None),
            'lm_responses': shared.get('lm_responses', None),
            'generation_prompt': shared.get('generation_prompt'),
            'generator_input': shared.get('generator_input'),
            'generator_output': shared.get('generator_output'),
            'generator_notes': shared.get('generator_notes'),
            'generator_metadata': shared.get('generator_metadata'),
            'generator_stdout': shared.get('generator_stdout'),
            'generator_stderr': shared.get('generator_stderr'),
            'generator_error': shared.get('generator_error'),
            'activated_blocks': shared.get('activated_blocks') or [],
            'selected_block_nodes': shared.get('selected_block_nodes') or [],
            'block_execution_trace': shared.get('block_execution_trace') or [],
            'block_collision_errors': shared.get('block_collision_errors') or [],
            'evaluation': evaluation,
            'evaluation_signal': (
                shared.get('evaluation_signal')
                if isinstance(shared.get('evaluation_signal'), (int, float))
                else _evaluation_signal_from_payload(
                    evaluation=evaluation,
                    objective=dict((shared.get('backend_extensions') or {}).get('objective') or {}),
                )
            ),
            'evaluation_summary': reward_summary,
            'task_feedback_items': _normalize_task_feedback_items_payload(
                shared.get('task_feedback_items'),
                task_evaluation=task_evaluation,
            ),
            'backend_extensions': copy.deepcopy(shared.get('backend_extensions') or {}),
            'task_artifacts': task_artifacts,
            'stability_results': stability_noisy,
            'task_evaluation': task_evaluation,
            'reward_result': reward_result,
            'reward_summary': reward_summary,
            'applied_mutation_json': shared.get('applied_mutation_json', None),
            'referred_blocks': shared.get('referred_blocks') or set(),
        }
        
        shared.setdefault('results', {})
        shared.setdefault('success_idx', -1)
        shared['results'][shared['current_context_idx']] = res_info
        if shared.get('mutations') == [] or not shared.get('mutations'):
            shared['success_idx'] = -1
            return "task_not_improved"
        if _task_evaluation_is_success(evaluation):
            shared['success_idx'] = shared['current_context_idx']
            return "task_improved"
        if _task_evaluation_is_explicit_invalid(evaluation):
            shared['success_idx'] = -1
            return "error_calculation_failed"
        shared['success_idx'] = -1
        return "task_not_improved"
