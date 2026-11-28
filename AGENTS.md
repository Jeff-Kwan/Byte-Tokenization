# Byte Tokenization

- Work within this repository. Linear Attention Memory Dynamics is a separate investigation.
- Use the local Gated DeltaNet layers in `vendor/` as the sequence model. Put experiment code outside `vendor/` so changes to the baseline are easy to review.
- Keep WikiText under `data/` and out of Git. Use the training split for fitting and validation for model selection.
- Keep the project directory clean. Remove temporary files you create when they are no longer needed.
- Use only the minimal functional tests needed to verify the changed behavior. Avoid redundant checks and elaborate test suites.
- When the proposed algorithm changes, update docs/METHOD.md in the same change. Keep it a concise description of the current method.
- When a training optimization changes, update docs/OPTIMIZATIONS.md with its scope, controls, and measured tradeoffs.
- Every time you discover a mistake in the code, you must assess whether it carries wider impact in the repository, what it affects, and report to the user immediately.

- Execute the user’s batch size and trajectory count directly. Introduce microbatching or lower-memory substitutions only when explicitly requested. Report an actual out-of-memory failure with the measured configuration.

- Before launching a new hierarchy training configuration with large context length, batch size, or trajectory group size, test full forward/backward/optimizer steps at 100% emission, including warmed replay buffers, to check for OOM. Use the exact requested configuration and report failures; do not silently reduce it.
