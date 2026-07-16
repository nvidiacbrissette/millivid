#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./profile_brev.sh [options]

Runs Brev Nsight profiles sequentially:
  1. Autoencoder training
  2. MilliVid training baseline
  3. MilliVid training optimized

Options:
  --steps N                  Training steps per profile. Default: 100
  --nproc N                  torchrun processes per node. Default: 2
  --workspace-root PATH      Profile workspace root. Default: $PWD/runs
  --minecraft-video-count N  Raw videos to download during setup. Default: 3
  --autoencoder-batch-size N Autoencoder per-device batch size. Default: 8
  --millivid-batch-size N    Override MilliVid per-device batch size. Default: config
  --skip-setup               Do not run setup_brev.sh before profiling
  --skip-autoencoder         Skip autoencoder profile
  --skip-millivid-baseline   Skip baseline MilliVid profile
  --skip-millivid-optimized  Skip optimized MilliVid profile
  --offline                  Do not download missing profiling assets
  --cuda-trace-all-apis      Trace all CUDA APIs. Higher overhead.
  --trace LIST               Nsight trace list. Default: cuda-sw,nvtx
  --help                     Show this message
EOF
}

log() {
  printf '\033[1;34m[profile]\033[0m %s\n' "$*"
}

die() {
  printf '\033[1;31m[profile]\033[0m %s\n' "$*" >&2
  exit 1
}

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
steps=100
nproc=2
workspace_root="$repo_root/runs"
minecraft_video_count=3
autoencoder_batch_size=8
millivid_batch_size=""
run_setup=1
run_autoencoder=1
run_millivid_baseline=1
run_millivid_optimized=1
auto_download_missing_assets=1
cuda_trace_all_apis=0
nsys_trace="cuda-sw,nvtx"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --steps)
      steps="$2"
      shift 2
      ;;
    --nproc)
      nproc="$2"
      shift 2
      ;;
    --workspace-root)
      workspace_root="$2"
      shift 2
      ;;
    --minecraft-video-count)
      minecraft_video_count="$2"
      shift 2
      ;;
    --autoencoder-batch-size)
      autoencoder_batch_size="$2"
      shift 2
      ;;
    --millivid-batch-size)
      millivid_batch_size="$2"
      shift 2
      ;;
    --skip-setup)
      run_setup=0
      shift
      ;;
    --skip-autoencoder)
      run_autoencoder=0
      shift
      ;;
    --skip-millivid-baseline)
      run_millivid_baseline=0
      shift
      ;;
    --skip-millivid-optimized)
      run_millivid_optimized=0
      shift
      ;;
    --offline)
      auto_download_missing_assets=0
      shift
      ;;
    --cuda-trace-all-apis)
      cuda_trace_all_apis=1
      shift
      ;;
    --trace)
      nsys_trace="$2"
      shift 2
      ;;
    --help)
      usage
      exit 0
      ;;
    *)
      die "Unknown option: $1"
      ;;
  esac
done

cd "$repo_root"

if [[ "$run_setup" -eq 1 ]]; then
  log "Running Brev setup and downloading profiling assets."
  ./setup_brev.sh \
    --download-profile-assets \
    --minecraft-video-count "$minecraft_video_count" \
    --profile-steps "$steps" \
    --nproc "$nproc"
fi

source "$repo_root/.venv/bin/activate"
if [[ -f "$repo_root/.brev_profile_env.sh" ]]; then
  source "$repo_root/.brev_profile_env.sh"
fi

[[ -n "${NSYS_PATH:-}" && -x "$NSYS_PATH" ]] || die "NSYS_PATH is not set to an executable nsys binary. Run ./setup_brev.sh --download-profile-assets first."
"$NSYS_PATH" --version

need_autoencoder_assets=0
need_millivid_assets=0
if [[ "$run_autoencoder" -eq 1 && ! ( -n "${AUTOENCODER_DATASET:-}" && -d "$AUTOENCODER_DATASET" ) ]]; then
  need_autoencoder_assets=1
fi
if [[ "$run_millivid_baseline" -eq 1 || "$run_millivid_optimized" -eq 1 ]]; then
  if ! ( [[ -n "${LATENT_DATASET:-}" && -d "$LATENT_DATASET" ]] && [[ -n "${DECODER_CKPT:-}" && -f "$DECODER_CKPT" ]] ); then
    need_millivid_assets=1
  fi
fi

if [[ "$auto_download_missing_assets" -eq 1 ]]; then
  if [[ "$need_autoencoder_assets" -eq 1 ]]; then
    log "AUTOENCODER_DATASET is missing; downloading Minecraft videos and extracting frames."
    python -m scripts.download_profile_assets \
      --env-path "$repo_root/.brev_profile_env.sh" \
      --minecraft-videos \
      --minecraft-video-count "$minecraft_video_count" \
      --extract-frames
  fi
  if [[ "$need_millivid_assets" -eq 1 ]]; then
    log "LATENT_DATASET or DECODER_CKPT is missing; downloading latent profiling assets."
    python -m scripts.download_profile_assets \
      --env-path "$repo_root/.brev_profile_env.sh" \
      --latents
  fi
  if [[ "$need_autoencoder_assets" -eq 1 || "$need_millivid_assets" -eq 1 ]]; then
    source "$repo_root/.brev_profile_env.sh"
  fi
fi

if [[ "$run_autoencoder" -eq 1 ]]; then
  [[ -n "${AUTOENCODER_DATASET:-}" && -d "$AUTOENCODER_DATASET" ]] || die "AUTOENCODER_DATASET is missing. Run setup with --download-minecraft-videos, omit --offline, or set it manually."
fi
if [[ "$run_millivid_baseline" -eq 1 || "$run_millivid_optimized" -eq 1 ]]; then
  [[ -n "${LATENT_DATASET:-}" && -d "$LATENT_DATASET" ]] || die "LATENT_DATASET is missing. Run setup with --download-demo-assets, omit --offline, or set it manually."
  [[ -n "${DECODER_CKPT:-}" && -f "$DECODER_CKPT" ]] || die "DECODER_CKPT is missing. Run setup with --download-demo-assets, omit --offline, or set it manually."
fi

export MILLIVID_NVTX="${MILLIVID_NVTX:-1}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

nsys_args=(
  profile
  --trace="$nsys_trace"
  --sample=none
  --cpuctxsw=none
  --cuda-event-trace=false
  --pytorch=none
  --force-overwrite=true
)
if [[ "$cuda_trace_all_apis" -eq 1 ]]; then
  nsys_args+=(--cuda-trace-all-apis=true)
fi

common_train_args=(
  training.num_steps="$steps"
  training.profiling.enabled=false
  wandb.mode=disabled
  on_existing_workspace=overwrite
)

millivid_batch_override=()
if [[ -n "$millivid_batch_size" ]]; then
  millivid_batch_override=(data_loader.train.per_device_batch_size="$millivid_batch_size")
fi

run_profile() {
  local label="$1"
  local workspace="$2"
  local output="$3"
  shift 3

  log "Starting $label profile."
  mkdir -p "$workspace"
  MILLIVID_NVTX="$MILLIVID_NVTX" \
  WANDB_MODE="$WANDB_MODE" \
  WORKSPACE="$workspace" \
  "$NSYS_PATH" "${nsys_args[@]}" \
    --output="$output" \
    torchrun --standalone --nproc_per_node="$nproc" train.py "$@"
  log "Finished $label profile: ${output}.nsys-rep"
}

if [[ "$run_autoencoder" -eq 1 ]]; then
  run_profile \
    "autoencoder training" \
    "$workspace_root/autoencoder_profile_$steps" \
    "$workspace_root/autoencoder_profile_$steps/nsys_autoencoder" \
    +experiment=main_autoencoder \
    "dataset.path=[$AUTOENCODER_DATASET]" \
    data_loader.train.per_device_batch_size="$autoencoder_batch_size" \
    "${common_train_args[@]}"
fi

if [[ "$run_millivid_baseline" -eq 1 ]]; then
  run_profile \
    "MilliVid baseline training" \
    "$workspace_root/baseline_profile_$steps" \
    "$workspace_root/baseline_profile_$steps/nsys_baseline" \
    +experiment=main_millivid \
    "dataset.path=[$LATENT_DATASET]" \
    "model.decoder_path=[$DECODER_CKPT]" \
    "${millivid_batch_override[@]}" \
    "${common_train_args[@]}"
fi

if [[ "$run_millivid_optimized" -eq 1 ]]; then
  run_profile \
    "MilliVid optimized training" \
    "$workspace_root/optimized_profile_$steps" \
    "$workspace_root/optimized_profile_$steps/nsys_optimized" \
    +experiment=main_millivid \
    "dataset.path=[$LATENT_DATASET]" \
    "model.decoder_path=[$DECODER_CKPT]" \
    "${millivid_batch_override[@]}" \
    training.optimizations.enabled=true \
    "${common_train_args[@]}"
fi

log "All requested profiles complete."
