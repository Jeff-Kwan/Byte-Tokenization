# Byte Tokenization

- Keep work scoped to this project; Linear Attention Memory Dynamics is separate.
- Use training data for fitting and validation data for model selection. Keep datasets and run artifacts out of Git.
- Keep the repository clean; remove temporary files when finished.
- Use minimal functional tests that verify changed behavior.
- Update the method documentation when the algorithm changes, and optimization documentation when execution changes; record controls and measured tradeoffs.
- Report discovered code mistakes promptly, including their wider impact and affected results.
- Honor the requested batch size and trajectory count. Use microbatching or lower-memory substitutions only when explicitly requested.
- Before large hierarchy training configurations, test full forward/backward/optimizer steps at 100% emission with warmed replay buffers and the exact requested configuration. Report actual OOM failures and their configuration; never silently reduce it.
