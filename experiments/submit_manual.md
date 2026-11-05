# Submit manual: data scaling & domain adaptation

How to finalize the configs and run the **data scaling** and **domain adaptation** experiments.
All paths are relative to `experiments/`. Run everything from the repo on the cluster (SLURM, `micromatch_env`).

## 0. Current state

- All configs write to the MIDL workspace: `/mnt/lustre-rzg/workspaces/ws/nim00020/u19382-micromatch-midl/<dataset>/...`
- Confidence threshold is fixed at `confidence_threshold: 0.7` in all semi-supervised configs. The confidence threshold
  scheduler is **not** used: do not add back `ct_scheduler`, `ct_increase`, `ct_last_step`, `ct_step`,
  `ct_warm_up_iterations`, `min_ct`, `max_ct`.
- Configs that still need the best semi-supervised setup are marked with `# TODO` comments. The submit scripts
  **skip every config that still contains `# TODO`**. Step 1 resolves them.

Config layout:

| Experiment | Configs | Notes |
|---|---|---|
| Data scaling | `{cremi,mito_em,seymour}/data_scaling/config_{2,3,4}blocks.yaml` | semi-supervised only |
| Domain adaptation | `{mito_em,seymour}/domain_adaptation/<target>/config_{train_supervised,train_semisupervised,da_semisupervised,da_unsupervised}.yaml` | mito_em targets: beta jurkat macro podo sperm stem (mossy, pyra excluded: no data); seymour targets: fafb igor microns platy |
| Zero-shot (DA) | `mito_em/domain_adaptation/<target>/config_{mitonet,microsam}.yaml`, `seymour/domain_adaptation/<target>/config_microsam.yaml` | keep; not runnable yet, see step 4 |

## 1. Determine the best semi-supervised setup (per dataset)

Results of the model benchmarking are CSVs in
`/mnt/vast-kisski/projects/kisski_vfm_pape/u32848/micro_match/results/<dataset>/model_benchmarking/evaluation/<model_name>_test_results.csv`
(the `output_dir` of the model_benchmarking configs). The copies in `u19382-micromatch-midl` are outdated/partial and
`u19382-micromatch-results` only holds the supervised benchmark — do not rank from those.
Use the `all-averaged` row. Semi-supervised models are the ones starting with `fix-match`, `mean-teacher`, `uni-matchv2`.

- **cremi**: rank by `cremi_score` (**lower is better**)
- **mito_em, seymour**: rank by `msa` (higher is better)

```python
import glob, os, pandas as pd
B = "/mnt/vast-kisski/projects/kisski_vfm_pape/u32848/micro_match/results"
for ds, metric, asc in [("cremi", "cremi_score", True), ("mito_em", "msa", False), ("seymour", "msa", False)]:
    rows, incomplete = [], []
    for f in sorted(glob.glob(f"{B}/{ds}/model_benchmarking/evaluation/*_test_results.csv")):
        name = os.path.basename(f).replace("_test_results.csv", "")
        if name.startswith(("fix-match", "mean-teacher", "uni-matchv2")):
            df = pd.read_csv(f).set_index("dataset")
            if "all-averaged" in df.index:
                rows.append((name, round(float(df.loc["all-averaged", metric]), 4)))
            else:
                incomplete.append(name)  # evaluation not finished
    print(f"{ds} ({metric}, {'lower' if asc else 'higher'} is better):")
    for name, value in sorted(rows, key=lambda r: r[1], reverse=not asc):
        print(f"  {value}  {name}")
    print("  incomplete:", incomplete)
```

**Check for completeness first.** Some benchmark runs may still be missing (e.g. seymour had no `uni-matchv2-*` and few
`mean-teacher-*` results at the time of writing). If results are incomplete, report this to the user and ask whether
to proceed with the current best or wait — do not silently pick.

The benchmark config of the winner is `<dataset>/model_benchmarking/config_<method>_<backbone>.yaml`
(`model_name` `uni-matchv2-microsam-em` → `config_uni_matchv2_microsam_em.yaml`, `fix-match` → `config_fix_match.yaml`
= UNet without backbone).

## 2. Update the configs

For every config with `# TODO` markers (data scaling: per dataset; domain adaptation: all targets of that dataset),
copy the **model-specific settings from the winning benchmark config**:

| Key | Action |
|---|---|
| `backbone`, `model_type` | copy from benchmark config. If the winner is a UNet (`config_fix_match.yaml` / `config_mean_teacher.yaml`, no `backbone`), **delete** both keys. |
| `batch_size`, `patch_shape` | copy from benchmark config (they differ per backbone, e.g. SAM2/DINO use `batch_size: 2`, UNet uses `patch_shape: [24, 512, 512]`). |
| method flag | FixMatch / Mean Teacher: `separate_backward: True`; UniMatch v2: `complementary_dropout: True`. Exactly one, never both — each training script rejects the other flag. Supervised configs (`config_train_supervised.yaml`) get **no** method flag. |
| `model_name` | **must start with the method prefix** (`fix-match`, `mean-teacher`, `uni-matchv2`); the submit scripts choose the training script from it. Keep the experiment suffix, e.g. data scaling `uni-matchv2-microsam-em-2blocks`; domain adaptation `uni-matchv2-microsam-em-da-semisupervised`, `...-da-unsupervised`, `...-semisupervised`, and for supervised `microsam-em-supervised` (no method prefix needed there). Drop old suffixes like `-2` / `-ct05`. |

Do **not** change: data paths, `output_dir`, `raw_key`/`label_key`, `out_channels`, `affinity_transform`/`boundary_transform`,
`n_iterations`, `sup_warm_up_iterations`, `domain_adaptation`/`da_*` keys, `eval_input_dir`, `confidence_threshold`.

Then **remove all `# TODO` comment lines and inline `# TODO ...` comments**, and verify:

```bash
grep -rn "TODO" */data_scaling */domain_adaptation          # must be empty
python -c "import yaml,glob; [yaml.safe_load(open(f)) for f in glob.glob('*/data_scaling/*.yaml')+glob.glob('*/domain_adaptation/*/*.yaml')]; print('ok')"
```

All three training scripts (`train_fix_match.py`, `train_mean_teacher.py`, `train_uni_matchv2.py`) support domain
adaptation (`domain_adaptation: True` → supervised warm-up on the source data `da_sup_input_dir`, then semi-supervised
training on the target; without `sup_input_dir` the target training is purely unsupervised).

## 3. Submit

Always dry-run first and check the chosen training script per config:

```bash
DRY_RUN=1 ./submit_data_scaling.sh
DRY_RUN=1 ./submit_domain_adaptation.sh
```

Then submit training and evaluation (evaluation jobs wait for their training job via `afterok`, so submit training first):

```bash
./submit_data_scaling.sh && ./submit_data_scaling_evaluation.sh
./submit_domain_adaptation.sh && ./submit_domain_adaptation_evaluation.sh
```

| Script | Jobs | Runs | Partition |
|---|---|---|---|
| `submit_data_scaling.sh` | 9 (3 datasets × 3 block sizes), `<dataset>-data-scaling-<N>blocks` | `train_{fix_match,mean_teacher,uni_matchv2}.py` by `model_name` prefix | kisski-h100, 1 day |
| `submit_data_scaling_evaluation.sh` | 9, `eval-...` | cremi: `cremi/evaluate_cremi_model.py`; others: `evaluate_3d_model.py` | kisski A100, 4 h |
| `submit_domain_adaptation.sh` | 40 (10 targets × 4), `<dataset>-da-<target>-<experiment>` | supervised: `train_unetr.py`; others by `model_name` prefix | kisski-h100, 2 days |
| `submit_domain_adaptation_evaluation.sh` | 40, `eval-...` | `evaluate_3d_model.py` | kisski A100, 4 h |

Options for all scripts:
- positional args select datasets (default: all); domain adaptation also accepts `dataset/target`, e.g.
  `./submit_domain_adaptation.sh seymour mito_em/beta`
- `DRY_RUN=1` prints the `sbatch` commands only
- `ALLOW_TODO=1` submits configs that still contain `# TODO` (only for testing; never for real runs)

The scripts skip (with a message on stderr) configs with TODO markers, unknown `model_name` prefixes, missing input
data and excluded targets (mito_em/mossy, mito_em/pyra). Logs go to `experiments/logs/`.

Before running anything, ask the user for confirmation: this submits ~100 GPU jobs.

## 4. Not covered yet: zero-shot baselines

The evaluation scripts only read existing predictions from `<output_dir>/evaluation/predictions/<model_name>/`:

- **MitoNet** (`config_mitonet.yaml`, mito_em only): predictions via `mitonet_segmentation.py` (writes `.h5`), needs
  `empanada` which is **not installed in `micromatch_env`**. `mitonet_evaluation.py` reads `.n5` when the output path
  contains `mito_em` → mismatch with the `.h5` written by `mitonet_segmentation.py`; fix before evaluating.
- **microSAM-em** (`config_microsam.yaml`): `microsam_evaluation.py` expects `<ds_name>.tif` predictions, but there is
  **no script in the repo that generates them** (the `microsam-em` folders in model_benchmarking are fine-tuned UNETR
  results, not zero-shot). A prediction script (micro_sam automatic instance segmentation with `vit_b_em_organelles`
  on the target test split) and a submit script are still needed.

Ask the user how to proceed with these.

## 5. Afterwards

- Plotting scripts still use the old model names and the SAM vs µSAM-em split:
  `plotting/plot_{mitoem,seymour,single}_domain_adaptation.py` (`NAME_MAP`s) and `plotting/plot_data_scaling.py`
  (reads from a hard-coded local path `/Users/marei/...`). Update the name maps to the new `model_name`s.
- Commit only when the user asks.
