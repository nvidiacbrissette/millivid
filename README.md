<h1 align="center">MilliVid: Hierarchical Latents for Long-Range Consistency in Video Generation</h1>

<p align="center">
  <a href="https://ishaanchandratreya.github.io/">Ishaan Preetam Chandratreya</a><sup>*,1</sup>,
  <a href="https://davidcharatan.com/">David Charatan</a><sup>*,1</sup>,
  <a href="https://basile.be/about-me/">Basile Van Hoorick</a><sup>2</sup>,
  <a href="https://zakharos.github.io/">Sergey Zakharov</a><sup>2</sup>,
  <a href="https://vitorguizilini.github.io/">Vitor Guizilini</a><sup>2</sup>,
  <a href="https://web.mit.edu/phillipi/">Phillip Isola</a><sup>1</sup>,
  <a href="https://www.vincentsitzmann.com/">Vincent Sitzmann</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>Massachusetts Institute of Technology&nbsp;&nbsp;
  <sup>2</sup>Toyota Research Institute
</p>

<p align="center">
  <sup>*</sup>equal contribution
</p>

<h3 align="center">arXiv 2026</h3>

<p align="center">
  <a href="https://davidcharatan.com/millivid/">[Project Page]</a>
  <a href="https://arxiv.org/abs/2606.09056">[Paper]</a>
  <a href="https://github.com/dcharatan/millivid">[Code]</a>
  <a href="https://huggingface.co/charatan/millivid">[Models]</a>
  <a href="https://huggingface.co/datasets/charatan/loopcraft">[Dataset]</a>
  <a href="https://github.com/dcharatan/loopcraft-datagen">[Data Generation Scripts]</a>
</p>

> **TL;DR:** We present a long-memory autoregressive framework for video generation. A hierarchical latent space and coarse-to-fine rollout let it stay consistent many times longer than a conventional diffusion model under the same token budget.

## Abstract

Video generative models have become increasingly powerful, but long-range consistency remains challenging to achieve because even a few dozen frames require impractically long transformer sequence lengths. We show that this issue can be mitigated by generating video using coarse-to-fine rollout within a multi-scale token space. Our approach is simple: first, we pre-train an autoencoder that compresses each frame into a hierarchy of tokens, with levels ranging from the typical latent resolution to only a handful of tokens per frame. The coarsest levels capture the most consequential information—such as scene layout and semantics—while finer levels add high-frequency appearance and texture. Then, we train a video diffusion model to generate these tokens using coarse-to-fine rollout. By carefully controlling the level of detail at which frames are generated and used as context during each rollout step, we are able to preserve long-range consistency in geometry and object permanence while spending less compute on the long-range consistency of less perceptually relevant details. We validate this approach using a custom dataset of long Minecraft videos, where it produces substantially more consistent rollouts compared to existing baselines.

## Quick Start

### Setup

#### 1. Create a Conda environment and install dependencies.

```bash
conda create python=3.12 -n millivid
conda activate millivid
pip install -r requirements.txt
```

#### 2. Generate some videos!

Use the command below to generate videos with a pretrained MilliVid model. It will automatically download a tiny subset of the Loopcraft dataset and a pretrained MilliVid model.

```bash
python3 demo.py
```

If you want to compare MilliVid's outputs to the baselines' outputs, use `python3 demo.py --baselines` instead.

## Data Generation

The Loopcraft dataset was generated using a separate set of scripts that automate the collection of long Minecraft videos. If you want to generate your own data or reproduce our dataset, see the [loopcraft-datagen](https://github.com/dcharatan/loopcraft-datagen) repository.

## Training

1. **Data Collection:** Either download the training data [here](https://huggingface.co/datasets/charatan/loopcraft/tree/main/train_videos) or [generate your own](https://github.com/dcharatan/loopcraft-datagen).
2. **Conversion:** Convert the frames to a format optimized for fast random access for autoencoder training:
```bash
python3 -m scripts.extract_frames /path/to/dataset /path/to/autoencoder/dataset
```
3. **Autoencoder Training:** Train the hierarchical autoencoder (8xH200 node):
```bash
WORKSPACE=/path/to/autoencoder/workspace torchrun --standalone --nproc_per_node=8 train.py \   
    +experiment=main_autoencoder \
    dataset.path=[/path/to/autoencoder/dataset]
```
4. **Latent Encoding:** Encode latents (any node):
```bash
WORKSPACE=/path/to/autoencoder/workspace torchrun --standalone --nproc_per_node=1 evaluate.py \
    +experiment=main_autoencoder \
    dataset.path=[/path/to/autoencoder/dataset] \
    model.encode_in_path=[/path/to/dataset] \
    model.encode_out_path=[/path/to/latent/dataset] \
    checkpoint_step=128000 \
    split=all \
    batch_size=1
```
5. **Copy Index:** Copy the index to the latent dataset.
```bash
cp /path/to/dataset/index.json /path/to/latent/dataset/index.json
```
6. **Diffusion Model Training:** Train the diffusion model (8xH200 node):
```bash
WORKSPACE=/path/to/diffusion/workspace torchrun --standalone --nproc_per_node=8 train.py \   
    +experiment=main_millivid \
    model.decoder_path=[/path/to/autoencoder/checkpoint] \
    dataset.path=[/path/to/latent/dataset]
```

We recommend changing the experiment configurations to update the dataset and decoder locations rather than relying on command-line arguments.

## Brev Nsight Profiling

The repository includes a Brev setup helper that installs dependencies, prefers a
recent NVIDIA Nsight Systems package, downloads a small profiling dataset when
requested, and writes the environment variables used by the profiling commands.
As of July 13, 2026, the setup script falls back to NVIDIA's
`nsight-systems-2026.1.3_2026.1.3.425-1_amd64.deb` package if apt does not
expose a newer versioned `nsight-systems-*` package.

```bash
chmod +x setup_brev.sh profile_brev.sh
./profile_brev.sh --steps 100 --nproc 2
```

The setup helper downloads two small profiling datasets:

- Raw Loopcraft Minecraft `.mp4` videos from `charatan/loopcraft/train_videos`,
  then extracts them into `.frames` blobs for autoencoder training.
- Precomputed Loopcraft latent `.pyramid` files plus the published autoencoder
  decoder checkpoint for MilliVid training.

That command runs setup, downloads the profiling assets, and then captures:

1. Autoencoder training profile.
2. MilliVid baseline training profile.
3. MilliVid optimized training profile.

If you want to do setup and sanity checks without running profiles yet, use:

```bash
./setup_brev.sh --download-profile-assets --profile-steps 100 --nproc 2

source .venv/bin/activate
source .brev_profile_env.sh

"$NSYS_PATH" --version
test -d "$MINECRAFT_VIDEO_DATASET" && echo "raw videos ok"
test -d "$AUTOENCODER_DATASET" && echo "autoencoder dataset ok"
test -f "$DECODER_CKPT" && echo "decoder ok"
test -d "$LATENT_DATASET" && echo "dataset ok"
```

If setup has already completed and you only want to rerun profiles, use the same
runner with `--skip-setup`. It will still download missing profiling assets
unless you add `--offline`:

```bash
./profile_brev.sh --skip-setup --steps 100 --nproc 2
```

If you are using your own data instead of the downloaded profiling assets, set
these after sourcing `.brev_profile_env.sh`:

```bash
export MINECRAFT_VIDEO_DATASET=/path/to/raw/video/dataset
export AUTOENCODER_DATASET=/path/to/extracted/frame/dataset
export DECODER_CKPT=/path/to/autoencoder/checkpoint.ckpt
export LATENT_DATASET=/path/to/latent/dataset
```

Use fresh workspaces for each profile length, and disable the internal PyTorch
profiler during Nsight runs with `training.profiling.enabled=false`.
The autoencoder training profile uses the extracted Minecraft frame dataset:

```bash
mkdir -p "$PWD/runs/autoencoder_profile_100"

MILLIVID_NVTX=1 \
WANDB_MODE=disabled \
WORKSPACE="$PWD/runs/autoencoder_profile_100" \
"$NSYS_PATH" profile \
  --trace=cuda-sw,nvtx --sample=none --cpuctxsw=none \
  --cuda-event-trace=false --pytorch=none \
  --output="$PWD/runs/autoencoder_profile_100/nsys_autoencoder" --force-overwrite=true \
  torchrun --standalone --nproc_per_node=2 train.py \
    +experiment=main_autoencoder \
    "dataset.path=[$AUTOENCODER_DATASET]" \
    data_loader.train.per_device_batch_size=8 \
    training.num_steps=100 \
    training.profiling.enabled=false \
    wandb.mode=disabled \
    on_existing_workspace=overwrite
```

The MilliVid baseline profile keeps the default runtime path:

```bash
mkdir -p "$PWD/runs/baseline_profile_100"

MILLIVID_NVTX=1 \
WANDB_MODE=disabled \
WORKSPACE="$PWD/runs/baseline_profile_100" \
"$NSYS_PATH" profile \
  --trace=cuda-sw,nvtx --sample=none --cpuctxsw=none \
  --cuda-event-trace=false --pytorch=none \
  --output="$PWD/runs/baseline_profile_100/nsys_baseline" --force-overwrite=true \
  torchrun --standalone --nproc_per_node=2 train.py \
    +experiment=main_millivid \
    "dataset.path=[$LATENT_DATASET]" \
    "model.decoder_path=[$DECODER_CKPT]" \
    training.num_steps=100 \
    training.profiling.enabled=false \
    wandb.mode=disabled \
    on_existing_workspace=overwrite
```

The optimized profile enables the runtime changes under
`training.optimizations.*`:

```bash
mkdir -p "$PWD/runs/optimized_profile_100"

MILLIVID_NVTX=1 \
WANDB_MODE=disabled \
WORKSPACE="$PWD/runs/optimized_profile_100" \
"$NSYS_PATH" profile \
  --trace=cuda-sw,nvtx --sample=none --cpuctxsw=none \
  --cuda-event-trace=false --pytorch=none \
  --output="$PWD/runs/optimized_profile_100/nsys_optimized" --force-overwrite=true \
  torchrun --standalone --nproc_per_node=2 train.py \
    +experiment=main_millivid \
    "dataset.path=[$LATENT_DATASET]" \
    "model.decoder_path=[$DECODER_CKPT]" \
    training.num_steps=100 \
    training.profiling.enabled=false \
    wandb.mode=disabled \
    training.optimizations.enabled=true \
    on_existing_workspace=overwrite
```

## Useful Information for Extending MilliVid

- [Experiment Configuration README:](config/experiment/README.md) Configurations for various models and ablations.

## Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{chandratreya2026millivid,
  title     = {MilliVid: Hierarchical Latents for Long-Range Consistency in Video Generation},
  author    = {Chandratreya, Ishaan Preetam and Charatan, David and Van Hoorick, Basile and Zakharov, Sergey and Guizilini, Vitor and Isola, Phillip and Sitzmann, Vincent},
  booktitle = {arXiv},
  year      = {2026},
  url       = {https://davidcharatan.com/millivid},
}
```

## Acknowledgements

We thank Andrew Song and Hannah Schlueter for their feedback during the process of writing and editing the paper. This work was supported by the Toyota Research Institute (TRI) University 3.0 (URP) program, the National Science Foundation under Grant No. 2211259, by the Intelligence Advanced Research Projects Activity (IARPA) via Department of Interior/Interior Business Center (DOI/IBC) under 140D0423C0075, by the Amazon Science Hub, by the MIT-Google Program for Computing Innovation, by AMD via the MIT AI Hardware Program, and by a 2025 MIT Office of Research Computing and Data Seed Grant. The views and conclusions contained in this document are those of the authors and should not be interpreted as necessarily representing the official policies, either expressed or implied, of any other entity.
