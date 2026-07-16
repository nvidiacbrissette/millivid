#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./setup_brev.sh [options]

Sets up MilliVid for Brev-style GPU runs and prints baseline/optimized commands.

Options:
  --venv PATH              Virtualenv path. Default: .venv
  --python CMD             Python command. Default: python3.12, then python3
  --workspace-root PATH    Run workspace root. Default: $PWD/runs
  --experiment NAME        Experiment used in printed commands. Default: main_millivid
  --nproc N                GPU process count used in printed commands. Default: 2
                          Use --nproc auto to use all visible GPUs.
  --profile-steps N        Steps used in printed profiling commands. Default: 100
  --nsight-deb-url URL     Direct Nsight Systems .deb fallback URL.
  --download-demo-assets   Download small HF checkpoint/latent set for profiling
  --download-minecraft-videos
                           Download small raw Loopcraft Minecraft video subset
                           and extract .frames for autoencoder profiling
  --download-profile-assets
                           Download both Minecraft video frames and latent assets
  --minecraft-video-count N
                           Number of raw Minecraft videos to download. Default: 3
  --skip-system-packages   Do not attempt apt-get install of ffmpeg/libgl deps
  --skip-nsight            Do not attempt Nsight Systems install/check
  --skip-python-deps       Do not pip install requirements.txt
  --help                   Show this message

Environment overrides:
  TORCH_INDEX_URL          Optional PyTorch wheel index passed to pip.
  PIP_EXTRA_ARGS           Optional extra args appended to pip install commands.
  NSYS_PATH                Optional explicit path to the nsys binary.
  NSIGHT_SYSTEMS_PACKAGE   Optional package name. Default: newest visible package.
  NSIGHT_SYSTEMS_DEB_URL   Optional direct .deb fallback URL.
  NSIGHT_SYSTEMS_MIN_YEAR  Minimum accepted nsys release year. Default: 2026
EOF
}

log() {
  printf '\033[1;34m[setup]\033[0m %s\n' "$*"
}

warn() {
  printf '\033[1;33m[setup]\033[0m %s\n' "$*" >&2
}

die() {
  printf '\033[1;31m[setup]\033[0m %s\n' "$*" >&2
  exit 1
}

major_version() {
  "$1" --version 2>/dev/null | grep -Eo '20[0-9]{2}' | head -n 1 || true
}

is_good_nsys() {
  local candidate="$1"
  local year

  [[ -x "$candidate" ]] || return 1
  year="$(major_version "$candidate")"
  [[ -n "$year" && "$year" -ge "$nsight_min_year" ]]
}

find_nsys() {
  local candidate
  local candidates=()

  if [[ -n "${NSYS_PATH:-}" ]]; then
    candidates+=("$NSYS_PATH")
  fi
  if command -v nsys >/dev/null 2>&1; then
    candidates+=("$(command -v nsys)")
  fi
  while IFS= read -r candidate; do
    candidates+=("$candidate")
  done < <(
    find /opt/nvidia/nsight-systems /usr/lib/nsight-systems \
      /usr/local/cuda /usr/local/cuda-* \
      -type f -name nsys 2>/dev/null \
      | sort -Vr
  )

  for candidate in "${candidates[@]}"; do
    if is_good_nsys "$candidate"; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done

  return 1
}

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
venv_path="$repo_root/.venv"
python_cmd=""
workspace_root="$repo_root/runs"
experiment="main_millivid"
nproc="2"
profile_steps=100
download_demo_assets=0
download_minecraft_videos=0
minecraft_video_count=3
skip_system_packages=0
skip_nsight=0
skip_python_deps=0
apt_available=0
apt_runner=()
nsys_bin=""
profile_env_path="$repo_root/.brev_profile_env.sh"
nsight_deb_url_default="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/nsight-systems-2026.1.3_2026.1.3.425-1_amd64.deb"
nsight_deb_url="${NSIGHT_SYSTEMS_DEB_URL:-$nsight_deb_url_default}"
nsight_min_year="${NSIGHT_SYSTEMS_MIN_YEAR:-2026}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)
      venv_path="$2"
      shift 2
      ;;
    --python)
      python_cmd="$2"
      shift 2
      ;;
    --workspace-root)
      workspace_root="$2"
      shift 2
      ;;
    --experiment)
      experiment="$2"
      shift 2
      ;;
    --nproc)
      nproc="$2"
      shift 2
      ;;
    --profile-steps)
      profile_steps="$2"
      shift 2
      ;;
    --nsight-deb-url)
      nsight_deb_url="$2"
      shift 2
      ;;
    --download-demo-assets)
      download_demo_assets=1
      shift
      ;;
    --download-minecraft-videos)
      download_minecraft_videos=1
      shift
      ;;
    --download-profile-assets)
      download_demo_assets=1
      download_minecraft_videos=1
      shift
      ;;
    --minecraft-video-count)
      minecraft_video_count="$2"
      shift 2
      ;;
    --skip-system-packages)
      skip_system_packages=1
      shift
      ;;
    --skip-nsight)
      skip_nsight=1
      shift
      ;;
    --skip-python-deps)
      skip_python_deps=1
      shift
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

if [[ -z "$python_cmd" ]]; then
  if command -v python3.12 >/dev/null 2>&1; then
    python_cmd="python3.12"
  elif command -v python3 >/dev/null 2>&1; then
    python_cmd="python3"
  else
    die "Could not find python3.12 or python3 on PATH."
  fi
fi

log "Repo: $repo_root"
log "Python: $python_cmd"

if command -v apt-get >/dev/null 2>&1; then
  apt_available=1
  if command -v sudo >/dev/null 2>&1; then
    apt_runner=(sudo env DEBIAN_FRONTEND=noninteractive)
  else
    apt_runner=(env DEBIAN_FRONTEND=noninteractive)
  fi
fi

if [[ "$skip_system_packages" -eq 0 ]]; then
  if [[ "$apt_available" -eq 1 ]]; then
    log "Installing small system packages needed by video/image dependencies."

    if ! "${apt_runner[@]}" apt-get update; then
      warn "apt-get update failed; continuing with Python setup."
    elif ! "${apt_runner[@]}" apt-get install -y \
      ca-certificates \
      ffmpeg \
      libgl1 \
      libglib2.0-0 \
      wget; then
      warn "System package install failed; continuing with Python setup."
    fi
  else
    warn "apt-get not found; skipping system package install."
  fi
else
  log "Skipping system package install."
fi

if [[ "$skip_nsight" -eq 0 ]]; then
  if nsys_bin="$(find_nsys)"; then
    log "Nsight Systems already available: $nsys_bin"
  elif [[ "$apt_available" -eq 1 ]]; then
    log "Nsight Systems not found; enabling NVIDIA CUDA apt repo."
    . /etc/os-release
    cuda_repo="ubuntu${VERSION_ID//./}"
    keyring_url="https://developer.download.nvidia.com/compute/cuda/repos/${cuda_repo}/x86_64/cuda-keyring_1.1-1_all.deb"
    keyring_deb="/tmp/cuda-keyring_1.1-1_all.deb"

    if ! command -v wget >/dev/null 2>&1; then
      log "Installing wget for NVIDIA package downloads."
      if ! "${apt_runner[@]}" apt-get install -y ca-certificates wget; then
        warn "Could not install wget; Nsight Systems download may fail."
      fi
    fi

    if wget -q -O "$keyring_deb" "$keyring_url"; then
      if "${apt_runner[@]}" dpkg -i "$keyring_deb"; then
        "${apt_runner[@]}" apt-get update || true
      else
        warn "Could not install CUDA apt keyring."
      fi
    else
      warn "Could not download CUDA apt keyring from $keyring_url"
    fi

    log "Removing Ubuntu's unversioned Nsight Systems package if present."
    "${apt_runner[@]}" apt-get remove -y nsight-systems >/dev/null 2>&1 || true

    nsight_package="${NSIGHT_SYSTEMS_PACKAGE:-}"
    if [[ -z "$nsight_package" ]]; then
      nsight_package="$(
        apt-cache search '^nsight-systems-[0-9]' \
          | awk '{print $1}' \
          | sort -Vr \
          | head -n 1
      )"
    fi

    if [[ -z "$nsight_package" ]]; then
      warn "No versioned NVIDIA Nsight Systems package was visible to apt."
      warn "Avoid Ubuntu's unversioned nsight-systems package; it may install an old 2021 build."
    else
      log "Installing NVIDIA Nsight Systems package: $nsight_package"
      if ! "${apt_runner[@]}" apt-get install -y "$nsight_package"; then
        warn "Could not install $nsight_package via apt."
      fi
    fi

    if ! nsys_bin="$(find_nsys)"; then
      nsight_deb="/tmp/$(basename "$nsight_deb_url")"
      log "Trying direct Nsight Systems .deb fallback."
      if wget -q -O "$nsight_deb" "$nsight_deb_url"; then
        if ! "${apt_runner[@]}" apt-get install -y "$nsight_deb"; then
          warn "Could not install direct Nsight Systems package from $nsight_deb_url"
        fi
      else
        warn "Could not download direct Nsight Systems package from $nsight_deb_url"
      fi
    fi

    if nsys_bin="$(find_nsys)"; then
      log "Nsight Systems installed: $nsys_bin"
    else
      warn "Could not find a modern nsys binary after install."
      warn "Set NSYS_PATH=/path/to/nsys if Brev exposes Nsight elsewhere."
    fi
  else
    warn "Nsight Systems not found and apt-get is unavailable/skipped."
  fi
else
  log "Skipping Nsight Systems install/check."
fi

if [[ ! -d "$venv_path" ]]; then
  log "Creating virtualenv at $venv_path"
  "$python_cmd" -m venv "$venv_path"
else
  log "Using existing virtualenv at $venv_path"
fi

source "$venv_path/bin/activate"
python -m pip install --upgrade pip setuptools wheel ${PIP_EXTRA_ARGS:-}

if [[ "$skip_python_deps" -eq 0 ]]; then
  pip_args=()
  if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
    pip_args+=(--extra-index-url "$TORCH_INDEX_URL")
  fi
  log "Installing Python dependencies from requirements.txt"
  python -m pip install "${pip_args[@]}" -r requirements.txt ${PIP_EXTRA_ARGS:-}
else
  log "Skipping Python dependency install."
fi

if [[ "$download_demo_assets" -eq 1 ]]; then
  log "Downloading small demo checkpoint/latent set for profiling."
  python -m scripts.download_profile_assets \
    --env-path "$profile_env_path" \
    --latents
fi

if [[ "$download_minecraft_videos" -eq 1 ]]; then
  log "Downloading $minecraft_video_count raw Minecraft video(s) and extracting frames."
  python -m scripts.download_profile_assets \
    --env-path "$profile_env_path" \
    --minecraft-videos \
    --minecraft-video-count "$minecraft_video_count" \
    --extract-frames
fi

if [[ "$download_demo_assets" -eq 1 || "$download_minecraft_videos" -eq 1 ]]; then
  # Make the variables available for any checks this script performs. The user still
  # needs to source the file in their interactive shell before copy/pasting commands.
  source "$profile_env_path"
  log "Wrote profiling asset exports to $profile_env_path"
fi

mkdir -p "$workspace_root/baseline" "$workspace_root/optimized"

if [[ "$nproc" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    nproc="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"
    nproc="${nproc//[[:space:]]/}"
  else
    nproc="1"
  fi
fi
log "Using $nproc process(es) per node for torchrun commands."

log "Running import/GPU smoke check."
python - <<'PY'
import importlib

modules = ("torch", "hydra", "wandb", "av", "torchdata")
for name in modules:
    importlib.import_module(name)

import torch

print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"cuda_device_count={torch.cuda.device_count()}")
if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        print(f"cuda_device_{index}={torch.cuda.get_device_name(index)}")
PY

if [[ -z "$nsys_bin" ]] && nsys_bin="$(find_nsys)"; then
  :
fi
if [[ -n "$nsys_bin" ]]; then
  log "Nsight Systems check: $("$nsys_bin" --version | head -n 1)"
else
  warn "nsys is not on PATH; profiling command examples below will need Nsight Systems installed first."
  nsys_bin="nsys"
fi

if ! grep -Fq "export MILLIVID_NVTX=" "$profile_env_path" 2>/dev/null; then
  {
    printf '\n# Profiling defaults resolved by setup_brev.sh\n'
    printf 'export MILLIVID_NVTX=1\n'
    printf 'export WANDB_MODE=disabled\n'
  } >> "$profile_env_path"
fi

nsys_shell_hint=""
if [[ "$nsys_bin" != "nsys" ]]; then
  nsys_dir="$(dirname "$nsys_bin")"
  printf -v nsys_shell_hint '\nNsight Systems shell helper:\n  export NSYS_PATH="%s"\n  export PATH="%s:$PATH"\n' "$nsys_bin" "$nsys_dir"

  if ! grep -Fq "export NSYS_PATH=\"$nsys_bin\"" "$profile_env_path" 2>/dev/null; then
    {
      printf '\n# Nsight Systems resolved by setup_brev.sh\n'
      printf 'export NSYS_PATH="%s"\n' "$nsys_bin"
      printf 'export PATH="%s:$PATH"\n' "$nsys_dir"
    } >> "$profile_env_path"
    log "Wrote Nsight Systems exports to $profile_env_path"
  fi
fi

cat <<EOF

Setup complete.

Activate this environment:
  source "$venv_path/bin/activate"

Baseline run:
  WORKSPACE="$workspace_root/baseline" \\
  torchrun --standalone --nproc_per_node=$nproc train.py \\
    +experiment=$experiment \\
    "dataset.path=[\$LATENT_DATASET]" \\
    "model.decoder_path=[\$DECODER_CKPT]"

Optimized run:
  WORKSPACE="$workspace_root/optimized" \\
  torchrun --standalone --nproc_per_node=$nproc train.py \\
    +experiment=$experiment \\
    "dataset.path=[\$LATENT_DATASET]" \\
    "model.decoder_path=[\$DECODER_CKPT]" \\
    training.optimizations.enabled=true

Baseline Nsight Systems profile:
  mkdir -p "$workspace_root/baseline_profile_$profile_steps" && \\
  MILLIVID_NVTX=1 \\
  WANDB_MODE=disabled \\
  WORKSPACE="$workspace_root/baseline_profile_$profile_steps" \\
  "\${NSYS_PATH:-$nsys_bin}" profile \\
    --trace=cuda-sw,nvtx --sample=none --cpuctxsw=none \\
    --cuda-event-trace=false --pytorch=none \\
    --output="$workspace_root/baseline_profile_$profile_steps/nsys_baseline" --force-overwrite=true \\
    torchrun --standalone --nproc_per_node=$nproc train.py \\
      +experiment=$experiment \\
      "dataset.path=[\$LATENT_DATASET]" \\
      "model.decoder_path=[\$DECODER_CKPT]" \\
      training.num_steps=$profile_steps \\
      training.profiling.enabled=false \\
      wandb.mode=disabled \\
      on_existing_workspace=overwrite

Optimized Nsight Systems profile:
  mkdir -p "$workspace_root/optimized_profile_$profile_steps" && \\
  MILLIVID_NVTX=1 \\
  WANDB_MODE=disabled \\
  WORKSPACE="$workspace_root/optimized_profile_$profile_steps" \\
  "\${NSYS_PATH:-$nsys_bin}" profile \\
    --trace=cuda-sw,nvtx --sample=none --cpuctxsw=none \\
    --cuda-event-trace=false --pytorch=none \\
    --output="$workspace_root/optimized_profile_$profile_steps/nsys_optimized" --force-overwrite=true \\
    torchrun --standalone --nproc_per_node=$nproc train.py \\
      +experiment=$experiment \\
      "dataset.path=[\$LATENT_DATASET]" \\
      "model.decoder_path=[\$DECODER_CKPT]" \\
      training.num_steps=$profile_steps \\
      training.profiling.enabled=false \\
      wandb.mode=disabled \\
      training.optimizations.enabled=true \\
      on_existing_workspace=overwrite

Autoencoder Nsight Systems profile:
  mkdir -p "$workspace_root/autoencoder_profile_$profile_steps" && \\
  MILLIVID_NVTX=1 \\
  WANDB_MODE=disabled \\
  WORKSPACE="$workspace_root/autoencoder_profile_$profile_steps" \\
  "\${NSYS_PATH:-$nsys_bin}" profile \\
    --trace=cuda-sw,nvtx --sample=none --cpuctxsw=none \\
    --cuda-event-trace=false --pytorch=none \\
    --output="$workspace_root/autoencoder_profile_$profile_steps/nsys_autoencoder" --force-overwrite=true \\
    torchrun --standalone --nproc_per_node=$nproc train.py \\
      +experiment=main_autoencoder \\
      "dataset.path=[\$AUTOENCODER_DATASET]" \\
      data_loader.train.per_device_batch_size=8 \\
      training.num_steps=$profile_steps \\
      training.profiling.enabled=false \\
      wandb.mode=disabled \\
      on_existing_workspace=overwrite

Run all Brev profiles one after another:
  ./profile_brev.sh --skip-setup --steps $profile_steps --nproc $nproc

Useful profiling env:
  MILLIVID_NVTX=1   # default; keep NVTX ranges enabled
  MILLIVID_NVTX=0   # disable NVTX emission if needed
  WANDB_MODE=disabled

Typical Brev follow-up overrides:
  export MINECRAFT_VIDEO_DATASET=/path/to/raw/video/dataset
  export AUTOENCODER_DATASET=/path/to/extracted/frame/dataset
  export LATENT_DATASET=/path/to/latent/dataset
  export DECODER_CKPT=/path/to/autoencoder/checkpoint.ckpt

If you ran --download-demo-assets, --download-minecraft-videos, or --download-profile-assets:
  source "$profile_env_path"

$nsys_shell_hint

EOF
