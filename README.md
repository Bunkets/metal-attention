# metal-attention

Hand-written, benchmarked **decode-attention kernels for Apple Silicon**, written in Metal and
called from Python through MLX (`mx.fast.metal_kernel`), plus a textbook chapter (PDF) per milestone
explaining everything from first principles.

> Status: work in progress — see [`PROGRESS.md`](PROGRESS.md). Results below come only from
> `results/*.json` produced by the scripts in `bench/`.

## Setup

```bash
brew install uv typst
uv sync
uv run pytest
```

## Milestone 0 — hardware characterization

```bash
uv run python -m bench.bandwidth      # -> results/bandwidth.json
uv run python -m bench.compute        # -> results/compute.json
uv run python -m bench.plot_roofline  # -> results/plots/*.png|svg
```
