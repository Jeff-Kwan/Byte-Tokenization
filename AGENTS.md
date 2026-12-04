# AGENTS.md

## Repository Navigation

- Consult the READMEs in relevant subdirectories to understand the repository structure and how to use its components.

## Repository Hygiene

- Keep the repository clean and remove temporary files when finished.
- Keep datasets and run artifacts out of Git.
- Keep results in /docs/reports, not READMEs. READMEs should be minimal with navigation and functional descriptions only.
- Do experimental coding and development tests in /tmp. Do not introduce bloat to the main repository.

## Experimental Methodology

- Use training data for fitting and validation data for model selection.
- Honor the requested batch size and trajectory count (`G`).
- Use microbatching or lower-memory substitutions only when explicitly requested.

## Testing and Benchmarking

- Use minimal functional tests that verify changed behavior.
- Complete applicable correctness checks before benchmarking.
- Use focused CPU/GPU controls for small changes.
- Reserve broad compilation and capacity tests for relevant integration changes.

## Correctness and Engineering Integrity

- Report discovered code mistakes promptly, including their wider impact and affected results.
- Do not disable, bypass, or permanently cap existing functionality or optimizations and present the change as a fix.
- Explicitly disclose any temporary workaround, including:
  - The exact behavior changed.
  - Any lost functionality or performance.
  - Supporting evidence.
  - Remaining root-cause work.

## Documentation

- Update method documentation when the algorithm changes.
- Update optimization documentation when execution changes.
- Record experimental controls and measured tradeoffs.
