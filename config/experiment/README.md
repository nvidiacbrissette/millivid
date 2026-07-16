# Experiment Configurations

The experiment configurations are split into three categories:

- `main_*`: These are the main baseline comparisons.
- `ablation_*`: These are for ablations.
- `eval_*`: These are used for evaluation. See the notes below.

To use an experiment, append `+experiment=blah` or `+experiment=[blah1,blah2]` to the script you're trying to run. For example:

```bash
python3 -m train +experiment=main_millivid
```

## Optimized Runtime A/B Testing

Training uses the current runtime behavior by default. To test the optimized runtime
path, add this Hydra override to the same command:

```bash
training.optimizations.enabled=true
```

For example:

```bash
WORKSPACE=/path/to/workspace torchrun --standalone --nproc_per_node=4 train.py \
  +experiment=main_millivid \
  training.optimizations.enabled=true
```

Set `--nproc_per_node` to the number of GPUs you want to use. The Brev helper
defaults to 2 GPUs for profiling; use `--nproc auto` with `setup_brev.sh`, or
set `--nproc_per_node` manually, if you want to use every visible GPU. The
original paper training commands used 8-GPU nodes.

The optimized path enables pinned/persistent dataloading, non-blocking device
transfers, less frequent sync-heavy metric logging, and disables the internal
`torch.profiler` by default so external profilers such as Nsight can measure the
training loop with less interference. Override any individual setting under
`training.optimizations.*` if you want a narrower comparison.

For the exact Brev Nsight Systems setup and the sequential autoencoder,
baseline MilliVid, and optimized MilliVid 100-step profiles, see the top-level
README's "Brev Nsight Profiling" section or run:

```bash
./profile_brev.sh --steps 100 --nproc 2
```

The important profiling overrides are:

```bash
training.num_steps=100
training.profiling.enabled=false
wandb.mode=disabled
on_existing_workspace=overwrite
```

## Eval Configurations

Here's what the eval configurations do:

- `eval_autoencoder_test_set.yaml`: Used to point the autoencoder at the test set (e.g., for encoding test set latents).
- `eval_fake_model_ground_truth_latents.yaml`: Used to evaluate a fake model that outputs ground-truth video latents. This is used as an "upper bound" in our plots.
- `eval_fake_model_random_latents.yaml`: Used to evaluate a fake model that outputs randomly ordered ground-truth video latents. This is used as a "lower bound" in our plots. Note that models that suffer from exposure bias may perform worse than randomly ordered latents on many metrics.
- `eval_test_set_cascaded.yaml`: Used in conjunction with other experiments to point models at the cascaded test set latents.
- `eval_test_set.yaml`: Used in conjunction with other experiments to point models at the test set latents (i.e., the regular hierarchical ones).
