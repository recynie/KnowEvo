# KnowEvo Block Revision

Use this skill when revising one strategy block from an isolated curator workspace.

Workflow:
1. Read `TASK.md` first for the workspace-specific objective, evidence layout, and output contract.
2. Read `src/target_block.py` and `src/runtime_contract.py` before editing code.
3. Start with `evidence/revision_packet.json`, `evidence/representative_cases.json`, `evidence/summary.json`, `evidence/history_summary.json`, `evidence/diagnostics.json`, `evidence/case_index.json`, and `evidence/revision_lineage/index.json`.
4. Use those aggregate files to summarize helpful vs harmful cohort patterns before proposing code changes.
5. Treat `evidence/history_summary.json` and `evidence/revision_lineage/` as optional historical summary context only. Keep the current batch evidence primary.
6. Open only the specific raw case files referenced by `evidence/representative_cases.json` or strongly suggested by `evidence/case_index.json` / `evidence/diagnostics.json`.
7. Inspect at least 2 successful cases, at least 3 harmful accepted cases, and 1 auxiliary or boundary case when available before finalizing the diagnosis.
8. For larger cohorts, use `scratch/` for quick local quantification when it materially sharpens the diagnosis: mutation-position hotspots, residue-class changes, mutation-depth effects, sequence-window motifs, helpful-vs-harmful comparisons, and simple cohort tables.
9. For sequence-only tasks or `structure_input_policy: none`, do not invent structural explanations. Only discuss structure if the workspace includes explicit structural evidence that you actually inspected.
10. Do not open raw Rosetta provider payloads, per-residue JSON blobs, or `.pdb` files by default. Use `python tools/evidence_query.py ...` for targeted residue-level energy checks.
11. Never paste raw PDB text into the analysis or final code.
12. Write `output/revision_analysis.md` before editing the final class. Cite specific sample ids and workspace file paths.
13. The analysis should include:
    - contract issues and whether they are causal vs incidental
    - cohort pattern summary
    - helpful patterns
    - harmful patterns
    - mechanistic hypothesis
    - concrete design rules implied by the evidence
    - whether historical lineage agrees with or contradicts the current batch
    - self-check result
14. Keep the revised class deterministic, task-aware, and compatible with the runtime contract.
15. Do not stop at contract cleanup alone when the cohort evidence supports a better task-aware heuristic.
16. Write `output/revised_block.py` and keep the class name unchanged.
17. Run `python src/self_check_revision.py` and include the exact self-check result in `output/revision_analysis.md`.
18. Treat the task as scientific diagnosis and redesign, not parameter tuning. Explain the mechanistic hypothesis behind each important code change.
19. If bounded parallel work would materially help, you may use sub-agents / task delegation for read-only evidence gathering or scratch-only analysis. The parent agent must integrate the findings and own the final outputs.

Evidence priorities:
- Prefer local workspace evidence over external search.
- Prefer biological reasoning over score chasing. A good revision should articulate why the mechanism should work on some proteins and fail on others.
- Use curated evidence first and pull case detail only when it changes the diagnosis.
- Treat `structure_used_at_runtime` and `workspace_pdb_available_now` separately; cleanup can remove local PDB files without changing what the task used at runtime.
- Treat `summary.json`, `history_summary.json`, `diagnostics.json`, and `case_index.json` as first-class local evidence, not optional extras.
- Treat `revision_lineage/index.json` as a routing aid for historical analyses, not as authority over the current cohort.
- Do not rewrite unrelated files or create extra outputs.
- You may use `scratch/` for one-off local analysis scripts, but do not leave final deliverables there.
