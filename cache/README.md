# Caches

Reusable generated caches, ignored by Git except this README.

| Directory | Contents |
| --- | --- |
| `torchinductor/` | PyTorch compiler artifacts |
| `triton/` | Triton kernel artifacts |
| `replay-costs/` | Validated model/device/protocol cost artifacts prepared at setup |
| `checks/` | Versioned GPU-test compiler/backend caches |

Runtime defaults and queue launchers use these paths. Explicit external cache
environment settings override runtime defaults. Temporary scripts belong in
[`tmp/`](../tmp/README.md); run artifacts belong in `runs/`.
Legacy compiled artifacts can use a `tmp/torchinductor` compatibility link to
`cache/torchinductor/`; new runtime and launcher paths use `cache/` directly.
