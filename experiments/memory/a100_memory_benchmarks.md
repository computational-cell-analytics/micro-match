# GPU memory benchmarks on A100 80GB

Peak GPU memory of 3D semi-supervised training on `NVIDIA A100-SXM4-80GB` (grete, Oct 2026).
H100 nodes (`grete-h100`) have 94 GB, so configs that run there can still run out of memory on A100 80GB.

## Settings for A100 80GB

```bash
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --constraint=80gb_vram   # grete:shared also has 40 GB A100 nodes
```

| Method (3D, patch `[4, 512, 512]`) | Setting that fits |
|---|---|
| UniMatch v2 | `batch_size: 1` (`separate_backward` does not help) |
| Mean Teacher | `batch_size: 1`, or `batch_size: 2` with `separate_backward: True` |

## Synthetic benchmark

Jobs 16519374 and 16537769 (2026-10-06/07). Three training steps on random data, patch shape `[4, 512, 512]`,
mixed precision, `torch.cuda.max_memory_allocated()`. Values in GiB, `sep` = `separate_backward`.

| Method | Backbone | bs=1 | bs=1, sep | bs=2 | bs=2, sep | bs=3, sep |
|---|---|---|---|---|---|---|
| Mean Teacher | sam2 (`hvit_b`) | 46.5 | 25.2 | OOM | 48.2 | 71.3 |
| Mean Teacher | dinov3 (`vit_b`) | 41.6 | – | OOM | 43.3 | 63.6 |
| UniMatch v2 | sam2 (`hvit_b`) | 47.8 | 48.2 | OOM | OOM | – |
| UniMatch v2 | dinov3 (`vit_b`) | 42.8 | – | OOM | OOM | – |

The affinity setup (CREMI, 3 output channels, intensity-only augmenters) needs the same memory as the boundary setup.

## Test runs with real configs

Short training runs with the real configs and data (2026-10-08). Peak memory from `nvidia-smi` (includes the CUDA context and allocator cache).

| Job | Config | Iterations | Peak (MiB) |
|---|---|---|---|
| 16565897_0 | `cremi/ct_scheduling/repeats/config_meanteacher_sam2-1.yaml` (bs=2, sep) | 300 | 60375 |
| 16565897_1 | `cremi/ct_scheduling/repeats/config_uni_matchv2_sam2-1.yaml` (bs=1) | 550 | 61285 |
| 16567136_0 | `mito_em/ct_scheduling/channel_masks/config_meanteacher-1.yaml` | 50 | 52993 |
| 16567136_1 | `mito_em/ct_scheduling/channel_masks/config_meanteacher-2.yaml` | 50 | 50951 |
| 16567136_2 | `mito_em/ct_scheduling/channel_masks/config_uni_matchv2-3.yaml` | 50 | 61311 |
| 16567136_3 | `mito_em/ct_scheduling/channel_masks/config_uni_matchv2-2.yaml` | 50 | 61307 |
| 16567136_4 | `seymour/ct_scheduling/channel_masks/config_meanteacher-1.yaml` | 50 | 50951 |
| 16567136_5 | `seymour/ct_scheduling/channel_masks/config_meanteacher-2.yaml` | 50 | 52993 |
| 16567136_6 | `seymour/ct_scheduling/channel_masks/config_uni_matchv2-3.yaml` | 50 | 61309 |

All runs finished without running out of memory.
Note: these configs may have changed since (for example `mito_em/.../config_uni_matchv2-3.yaml` now uses dinov3 with `batch_size: 2`).

## Not benchmarked

FixMatch, SAM v1 and DINOv2 backbones, and 2D setups.
