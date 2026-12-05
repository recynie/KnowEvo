import logging
from treelib import Tree
from dataclasses import dataclass, field
from typing import Any
from rapidfuzz import fuzz
from scipy.stats import beta as beta_dist
from pathlib import Path
logger = logging.getLogger(__name__)
import numpy as np
SIMILARITY_THRESHOLD = 85

_CONDITION_COUNT_KEYS = (
    'condition_true_positive',
    'condition_false_positive',
    'condition_false_negative',
    'condition_true_negative',
)


def _condition_counts(runs_history: dict | None) -> dict[str, int]:
    history = runs_history or {}
    return {
        key: max(0, int(history.get(key, 0) or 0))
        for key in _CONDITION_COUNT_KEYS
    }


def _condition_metrics(runs_history: dict | None) -> dict[str, float]:
    counts = _condition_counts(runs_history)
    tp = counts['condition_true_positive']
    fp = counts['condition_false_positive']
    fn = counts['condition_false_negative']
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        'condition_precision': precision,
        'condition_recall': recall,
    }


def _condition_lcb(counts: dict[str, int]) -> float:
    tp = counts['condition_true_positive']
    fp = counts['condition_false_positive']
    fn = counts['condition_false_negative']
    precision_lcb = beta_dist.ppf(0.05, 1 + tp, 1 + fp)
    recall_lcb = beta_dist.ppf(0.05, 1 + tp, 1 + fn)
    return float(2 * precision_lcb * recall_lcb / (precision_lcb + recall_lcb))


@dataclass
class NodeData:
    op_list: list[dict[str, str]]
    current: str
    feedbacks: list[dict[tuple[int], dict]] = field(default_factory=list)
    rejected_feedbacks: list[dict] = field(default_factory=list)
    completed_feedback_cursor: int = 0
    completed_rejected_feedback_cursor: int = 0
    feedback_archive: list[dict] = field(default_factory=list)
    revision_history: list[dict[str, Any]] = field(default_factory=list)
    runs_history: dict = field(default_factory=lambda: {
        'total': 0,
        'success': 0,
        'screened_total': 0,
        'condition_rejected': 0,
        'condition_true_positive': 0,
        'condition_false_positive': 0,
        'condition_false_negative': 0,
        'condition_true_negative': 0,
        'no_mutation_cases': 0,
        'collision_cases': 0,
        'error_cases': 0,
        'potential': 0.0
    })
    last_outcome: str | None = None
    last_sample_id: str | None = None
    last_updated_at: str | None = None
    last_selected: str | None = None
    last_revision_status: str | None = None
    last_report_path: str | None = None
    selection_method: str = "posterior_lcb"

    def _posterior_parameters(self) -> tuple[int, int]:
        successes = self.runs_history.get("success", 0)
        failures = self.runs_history.get("total", 0) - successes
        return 1 + successes, 1 + failures

    @property
    def lcb_score(self) -> float:
        if self.selection_method == "condition_lcb":
            counts = _condition_counts(self.runs_history)
            if any(counts.values()):
                return _condition_lcb(counts)
        return float(beta_dist.ppf(0.05, *self._posterior_parameters()))

    def sampling_score(self) -> float:
        return float(np.random.beta(*self._posterior_parameters()))

    @property
    def score(self) -> float:
        return self.sampling_score()


def _relation_label_for_depth(depth_from_target: int) -> str:
    if depth_from_target <= 0:
        return "self"
    if depth_from_target == 1:
        return "parent"
    if depth_from_target == 2:
        return "grandparent"
    return f"ancestor_d{depth_from_target}"

class ContextBlock:
    def __init__(self, block_content: str, root_tag: str = "root", *, selection_method: str = "posterior_lcb"):
        if selection_method not in {"posterior_lcb", "condition_lcb"}:
            raise ValueError(f"Unknown node selection method: {selection_method!r}")
        self.selection_method = selection_method
        self.tree = Tree(identifier="variance tree")
        self.tree.create_node(
            tag=root_tag,
            identifier="0",
            data=NodeData(
                op_list=[{'op': 'ADD', 'addition': block_content}],
                current=block_content,
                selection_method=self.selection_method,
            )
        )
        self.show = self.tree.show
        self.to_json=self.tree.to_json
        self.refer_count=0
    def __len__(self):
        return len(self.tree)
    
    def data(self,nid:str) -> NodeData:
        if self.tree.get_node(nid) is None:
            raise ValueError('Invalid parameter `nid`')
        return self.tree[nid].data

    def content(self,nid:str) -> NodeData:
     return self.data(nid).current

    def ancestor_chain(self, nid: str) -> list[str]:
        if self.tree.get_node(nid) is None:
            raise ValueError("Invalid parameter `nid`")
        chain: list[str] = []
        current_nid: str | None = nid
        while current_nid is not None:
            chain.append(current_nid)
            parent = self.tree.parent(current_nid)
            current_nid = str(parent.identifier) if parent is not None else None
        return list(reversed(chain))

    def revision_lineage_entries(self, *, target_nid: str, block_id: int) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        ancestor_chain = self.ancestor_chain(target_nid)
        max_depth = len(ancestor_chain) - 1
        for depth_from_root, node_id in enumerate(ancestor_chain):
            depth_from_target = max_depth - depth_from_root
            relation_label = _relation_label_for_depth(depth_from_target)
            node_data = self.data(node_id)
            for history_index, history in enumerate(list(node_data.revision_history or []), start=1):
                if not isinstance(history, dict):
                    continue
                analysis_path = str(history.get("analysis_path") or "").strip()
                if not analysis_path:
                    continue
                entries.append(
                    {
                        "relation_label": relation_label,
                        "depth_from_target": depth_from_target,
                        "history_index_within_node": history_index,
                        "source_block_id": block_id,
                        "source_block_nid": node_id,
                        "epoch": history.get("epoch"),
                        "batch_label": history.get("batch_label"),
                        "created_at": history.get("created_at"),
                        "child_nid": history.get("child_nid"),
                        "analysis_path": analysis_path,
                    }
                )
        return entries


    @staticmethod
    def _fuzzy_replace(base: str, target: str, replacement: str) -> tuple[str, bool]:
        """Attempt exact replacement, falling back to fuzzy alignment."""
        if target in base:
          return base.replace(target, replacement), True
        
        logger.debug(f"Exact match failed for '{target}'. Trying fuzzy replace.")

        alignment = fuzz.partial_ratio_alignment(target, base, score_cutoff=SIMILARITY_THRESHOLD)
        
        if alignment:
            # Require at least 80% coverage of target to avoid partial-word replacement.
            pattern_len_matched = alignment.src_end - alignment.src_start
            if pattern_len_matched < len(target) * 0.8:
                logger.debug(f"Fuzzy match discarded: match coverage too low ({pattern_len_matched}/{len(target)})")
                return base, False

            start = alignment.dest_start
            end = alignment.dest_end
            if target:
                # Trim matched leading/trailing whitespace unless target includes it.
                while start < end and base[start].isspace() and not target[0].isspace():
                    start += 1
                while end > start and base[end-1].isspace() and not target[-1].isspace():
                    end -= 1
            logger.debug(
                f"Fuzzy match triggered (Score: {alignment.score:.2f}). "
            )
            
            new_text = base[:start] + replacement + base[end:]
            return new_text, True
            
        return base, False

    @staticmethod
    def _apply_op(base: str, op_list: list[dict[str, str]]) -> str:
        cur = base
        base_archive = base
        logger.debug(f"Applying ops: {str(op_list)[:40]}...")

        for op_dct in op_list:
            match op_dct:
                case {'op': 'ADD', 'addition': addition}:
                    cur = cur + '\n' + addition
                case {'op': 'REMOVE', 'substr': target}:
                    cur, changed = ContextBlock._fuzzy_replace(cur, target, "")
                    if not changed:
                        logger.warning(
                            f"Invalid `-` op: substr '{target}' to be removed not found "
                            f"(even with fuzzy threshold {SIMILARITY_THRESHOLD})"
                        )
                case {'op': 'REPLACE', 'old': old_str, 'new': new_str}:
                    cur, changed = ContextBlock._fuzzy_replace(cur, old_str, new_str)
                    if not changed:
                        logger.warning(
                            f"Invalid `>` op: substr '{old_str}' to be replaced not found "
                            f"(even with fuzzy threshold {SIMILARITY_THRESHOLD})"
                        )
                case {'op': illegal_op}:
                    logger.error(f"Illegal param op: {illegal_op}, must be one of ['ADD', 'REMOVE', 'REPLACE']")
                case _:
                    logger.error(f"Illegal op_dict in op_list: {op_dct}")
        if not op_list:
            logger.warning("Empty `op_list`.")
        if cur == base_archive and op_list:
            logger.warning("No valid Op.")

        return cur
        
    def add_op(
            self, 
            op_list: list[dict[str, str]]|None,
            parent_nid:str=None, 
            feedbacks: list = None,
            runs_history: dict|None = None,
        ) -> str:
        if feedbacks is None:
            feedbacks = []
        if op_list is None:
            op_list = []
        default_runs_history = {
            'total': 0,
            'success': 0,
            'screened_total': 0,
            'condition_rejected': 0,
            'condition_true_positive': 0,
            'condition_false_positive': 0,
            'condition_false_negative': 0,
            'condition_true_negative': 0,
            'no_mutation_cases': 0,
            'collision_cases': 0,
            'error_cases': 0,
            'potential': 0.0,
        }
        effective_runs_history = default_runs_history.copy()
        if runs_history:
            effective_runs_history.update(runs_history)
        if parent_nid is None:
            parent_nid=op_list.get('parent_nid')
            if parent_nid is None:
                raise ValueError('No `parent_nid` in params or `op`')
        new_text = self._apply_op(self.tree[parent_nid].data.current, op_list)
        
        new_head = str(len(self))
        new_tag = f"op{len(self)}"
        
        self.tree.create_node(
            tag=new_tag,
            identifier=new_head,
            parent=parent_nid,
            data=NodeData(
                op_list=op_list,
                current=new_text,
                feedbacks=feedbacks,
                runs_history=effective_runs_history,
                selection_method=self.selection_method,
            )
        )
        return new_head

    def sample_with_trace(
        self,
        temperature: float = 0.5,
        *,
        allowed_node_ids: set[str] | None = None,
    ) -> tuple[str, dict]:
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Sampling temperature must be finite and positive")

        candidates = []
        omitted_node_ids = []
        for node in self.tree.all_nodes():
            if allowed_node_ids is not None and node.identifier not in allowed_node_ids:
                omitted_node_ids.append(node.identifier)
                continue
            candidates.append({"node_id": node.identifier, "score": node.data.sampling_score()})
        if not candidates:
            raise ValueError("No eligible nodes for sampling")

        scores = np.array([candidate["score"] for candidate in candidates])
        weights = np.exp((scores - scores.max()) / temperature)
        probabilities = weights / weights.sum()
        for candidate, probability in zip(candidates, probabilities):
            candidate["prob"] = float(probability)

        selected = candidates[np.random.choice(len(candidates), p=probabilities)]["node_id"]
        return selected, {
            "selected_node_id": selected,
            "temperature": temperature,
            "eligible_candidates_count": len(candidates),
            "ineligible_candidates_count": len(omitted_node_ids),
            "omitted_node_ids": sorted(omitted_node_ids),
            "candidates": sorted(candidates, key=lambda item: item["prob"], reverse=True),
        }

    def sample(self, temperature: float = 0.5) -> str:
        selected, _ = self.sample_with_trace(temperature=temperature)
        return selected

    def to_dict(self):
        """Convert the block tree into a serializable dictionary."""
        raw_dict = self.tree.to_dict(with_data=True)
        def clean_node(node_dict):
            new_dict = {}
            for key, val in node_dict.items():
                cleaned_val = {}
                
                if 'data' in val:
                    data_obj = val['data']
                    if isinstance(data_obj, NodeData):
                        cleaned_val['data'] = [d['op'] for d in data_obj.op_list]
                        cleaned_val['runs_history']=data_obj.runs_history
                        cleaned_val['lcb_score']=float(round(data_obj.lcb_score,2))
                        total = data_obj.runs_history.get('total', 0) or 0
                        success = data_obj.runs_history.get('success', 0) or 0
                        screened_total = data_obj.runs_history.get('screened_total', 0) or 0
                        condition_metrics = _condition_metrics(data_obj.runs_history)
                        cleaned_val['accepted_accuracy'] = float(round(success / total, 4)) if total else 0.0
                        cleaned_val['accept_rate'] = float(round(total / screened_total, 4)) if screened_total else 0.0
                        cleaned_val['condition_precision'] = float(round(condition_metrics['condition_precision'], 4))
                        cleaned_val['condition_recall'] = float(round(condition_metrics['condition_recall'], 4))
                        cleaned_val['feedback_count'] = len(data_obj.feedbacks)
                        cleaned_val['completed_feedback_cursor'] = int(
                            getattr(data_obj, 'completed_feedback_cursor', 0) or 0
                        )
                        cleaned_val['completed_rejected_feedback_cursor'] = int(
                            getattr(data_obj, 'completed_rejected_feedback_cursor', 0) or 0
                        )
                        cleaned_val['new_feedback_count'] = max(
                            0,
                            len(data_obj.feedbacks) - cleaned_val['completed_feedback_cursor'],
                        )
                        cleaned_val['new_rejected_feedback_count'] = max(
                            0,
                            len(data_obj.rejected_feedbacks) - cleaned_val['completed_rejected_feedback_cursor'],
                        )
                        cleaned_val['pending_feedback_count'] = cleaned_val['new_feedback_count']
                        cleaned_val['pending_rejected_feedback_count'] = cleaned_val['new_rejected_feedback_count']
                        cleaned_val['archived_feedback_count'] = len(data_obj.feedback_archive)
                        cleaned_val['revision_history_count'] = len(data_obj.revision_history)
                        cleaned_val['last_outcome'] = data_obj.last_outcome
                        cleaned_val['last_sample_id'] = data_obj.last_sample_id
                        cleaned_val['last_updated_at'] = data_obj.last_updated_at
                        cleaned_val['last_selected'] = data_obj.last_selected
                        cleaned_val['last_revision_status'] = data_obj.last_revision_status
                        cleaned_val['last_report_path'] = data_obj.last_report_path
                        latest_revision = (
                            data_obj.revision_history[-1]
                            if data_obj.revision_history and isinstance(data_obj.revision_history[-1], dict)
                            else {}
                        )
                        cleaned_val['latest_revision_analysis_path'] = (
                            str(latest_revision.get('analysis_path') or '').strip() or None
                        )
                    else:
                        logger.warning(f"No `NodeData` in op{key}")
                        cleaned_val['data'] = data_obj
                
                if 'children' in val:
                    cleaned_val['children'] = [clean_node(child) for child in val['children']]
                
                new_dict[key] = cleaned_val
            return new_dict

        return clean_node(raw_dict)
    
    def save(self,save_dir:Path):
        """Save each node in the ContextBlock under `save_dir`."""
        if save_dir is None:
            raise ValueError('`dir` must not be None')
        save_dir.mkdir(parents=True, exist_ok=True)
        for node in self.tree.all_nodes():
            data = node.data
            if not isinstance(data, NodeData):
                logger.warning(f"Node '{node.identifier}' has no valid NodeData; skip saving.")
                continue
            file_path = save_dir / f"{node.identifier}.md"
            file_path.write_text(data.current, encoding='utf-8')

    def __add__(self,other) -> "Context":
        """Sample a node from this block and combine it into a Context."""
        if isinstance(other, ContextBlock):
            return Context(context_blocks_with_nid=[(self,self.sample()), other])
        if isinstance(other, Context):
            return Context(context_blocks_with_nid=[*other.blocks, (self,self.sample())])
        return NotImplemented
        
    def __radd__(self, other):
        if other == 0:
            return Context([(self,self.sample())])
        return NotImplemented

class Context:
    def __init__(self,context_blocks_with_nid:list[tuple[ContextBlock,str]]):
        self.blocks:list[tuple[ContextBlock,str]]=context_blocks_with_nid
        self.feedback_list:list[dict]=[]

    def __len__(self):
        return len(self.blocks)

    def __add__(self, other) -> "Context":
        if isinstance(other, ContextBlock):
            return Context([*self.blocks, (other,other.sample())])
        if isinstance(other, Context):
            return Context([*self.blocks, *other.blocks])
        return NotImplemented
    def get_masked_context(self,mask_list:list=[]) -> str:
        s=''
        for i,(b,nid) in enumerate(self.blocks):
            if i in mask_list:
                s+=f'# Block-{i}\n[This block is masked.]\n\n'
                logger.debug(f"Block-{i} is masked.")
                continue
            s+=f'# Block-{i}\n{b.content(nid)}\n\n'
        return s    
    @property
    def context(self) -> str:
        s=''
        for i,(b,nid) in enumerate(self.blocks):
            s+=f'# Block-{i}\n{b.content(nid)}\n\n'
        return s

    def context_plain(self,idx_shown:list[int]=None) -> str:
        s=''
        if idx_shown is None:
            for bid,(b,nid) in enumerate(self.blocks):
                s+=f'[Block-{bid}]\n{b.content(nid)}\n\n'
        else:
            for bid in idx_shown:
                b,nid=self.blocks[bid]
                s+=f'[Block-{bid}]\n{b.content(nid)}\n\n'
        return s

    def context_with_temp_op(self,op:list[dict[str,str]],bid:int) -> str:
        s=''
        for i,(b,nid) in enumerate(self.blocks):
            if i==bid:
                block_string=ContextBlock._apply_op(base=b.content(nid),op_list=op)
                s+=f'# Block-{i}\n{block_string}\n\n'
            else:
                s+=f'# Block-{i}\n{b.content(nid)}\n\n'
        return s

    @property
    def detailed_context(self) -> str:
        s=''
        for i,(b,nid) in enumerate(self.blocks):
            s+=f'## Block-op{nid}-{i}\n{b.content(nid)}\n\n'
        return s
    
    @property
    def block_info(self)->str:
        l=[]
        for i,(b,nid) in enumerate(self.blocks):
            l.append(f'b{i}n{nid}')
        return '_'.join(l)

    def add_feedback(self,feedback:dict) -> bool:
        """Record forward-pass feedback on the referenced blocks in this context."""
        referred_blocks:set=feedback['result'].get('referred_blocks',set())
        try:
            if referred_blocks:
                for block_idx in referred_blocks:
    
                    block,nid=self.blocks[int(block_idx)]
                    block.data(nid).feedbacks.append(feedback)
                    block.data(nid).runs_history['total']+=1
                    if feedback['is_successful']:
                        block.data(nid).runs_history['success']+=1
                    if feedback.get('is_potential',False):
                        block.data(nid).runs_history['potential']+=1
        except Exception as e:
            logger.error(f"Failed to add feedback to context: {e}")
            return False
        return True

    def to_list(self) -> list[dict]:
        return [b.to_dict() for b,nid in self.blocks]
