# metal-attention

Attention kernels for Apple Silicon (Metal via MLX) + a textbook PDF per milestone.

- **The full spec is `PROJECT_SPEC.md`. Read it at the start of every session and after every context reset.**
- **Current state is in `PROGRESS.md`.** Read it before doing anything; update it as you work.
- Machine: Apple M2, 8 GB unified memory. Keep working sets ≤ ~1.5 GB.
- Never fabricate benchmark numbers or citations. Every number comes from `results/*.json`.
- Commit per milestone; never push.
