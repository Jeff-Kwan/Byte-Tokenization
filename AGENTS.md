# Byte Tokenization

- Keep work scoped to this project; Linear Attention Memory Dynamics is separate.
- Use training data for fitting and validation data for model selection. Keep datasets and run artifacts out of Git.
- Keep the repository clean; remove temporary files when finished.
- Use minimal functional tests that verify changed behavior.
- Finish applicable correctness checks before benchmarking. Use focused CPU/GPU controls for small changes; reserve broad compilation and capacity tests for relevant integration changes.
- Update the method documentation when the algorithm changes, and optimization documentation when execution changes; record controls and measured tradeoffs.
- Report discovered code mistakes promptly, including their wider impact and affected results.
- Honor the requested batch size and trajectory count. Use microbatching or lower-memory substitutions only when explicitly requested.
- Before large hierarchy training configurations, stress full forward/backward/optimizer steps at about 60% emission with warmed replay buffers and the exact requested configuration. Treat preflight OOMs as soft memory-headroom warnings, not launch blockers; report the failing configuration and never silently reduce batch/G. Extreme-density checks are optional. Actual training OOMs remain errors.
- Do not disable, bypass, or permanently cap existing functionality or optimizations and call it a fix. Explicitly disclose any temporary workaround, the exact behavior changed, lost functionality or performance, supporting evidence, and remaining root-cause work.
