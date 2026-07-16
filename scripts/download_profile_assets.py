import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download


LOOPCRAFT_REPO = "charatan/loopcraft"
MILLIVID_REPO = "charatan/millivid"
DECODER_FILENAME = "autoencoder_3zg3ovzdhnun_128000.ckpt"
LATENT_DIR = "test_latents_3zg3ovzdhnun_128000"
LATENT_FILENAMES = (
    f"{LATENT_DIR}/008/071.pyramid",
    f"{LATENT_DIR}/008/318.pyramid",
    f"{LATENT_DIR}/008/490.pyramid",
)


def update_env_file(path: Path, exports: dict[str, Path | str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = set(exports)
    lines = []
    if path.exists():
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if any(stripped.startswith(f"export {key}=") for key in keys):
                continue
            lines.append(line)

    if lines and lines[-1] != "":
        lines.append("")
    for key, value in exports.items():
        lines.append(f'export {key}="{value}"')
    lines.append("")
    path.write_text("\n".join(lines))


def download_latent_assets(env_path: Path) -> None:
    decoder = hf_hub_download(
        repo_id=MILLIVID_REPO,
        repo_type="model",
        filename=DECODER_FILENAME,
        local_dir="checkpoints",
    )

    index = hf_hub_download(
        repo_id=LOOPCRAFT_REPO,
        repo_type="dataset",
        filename=f"{LATENT_DIR}/index_unfiltered.json",
        local_dir="examples",
    )

    for filename in LATENT_FILENAMES:
        hf_hub_download(
            repo_id=LOOPCRAFT_REPO,
            repo_type="dataset",
            filename=filename,
            local_dir="examples",
        )

    index_path = Path(index)
    with index_path.open("r") as f:
        data = json.load(f)

    data = {
        key: value
        for key, value in data.items()
        if (index_path.parent / key).with_suffix(".pyramid").exists()
    }

    with (index_path.parent / "index.json").open("w") as f:
        json.dump(data, f)

    update_env_file(
        env_path,
        {
            "DECODER_CKPT": Path(decoder).resolve(),
            "LATENT_DATASET": index_path.parent.resolve(),
        },
    )


def download_minecraft_videos(
    env_path: Path,
    video_count: int,
    raw_dir: Path,
    frames_dir: Path,
    extract_frames: bool,
) -> None:
    index_path = Path(
        hf_hub_download(
            repo_id=LOOPCRAFT_REPO,
            repo_type="dataset",
            filename="train_videos/index.json",
        )
    )
    with index_path.open("r") as f:
        full_index = json.load(f)

    selected = dict(sorted(full_index.items())[:video_count])
    raw_dir.mkdir(parents=True, exist_ok=True)

    for key in selected:
        source = Path(
            hf_hub_download(
                repo_id=LOOPCRAFT_REPO,
                repo_type="dataset",
                filename=f"train_videos/{key}.mp4",
            )
        )
        destination = (raw_dir / key).with_suffix(".mp4")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or destination.stat().st_size != source.stat().st_size:
            shutil.copy2(source, destination)

    with (raw_dir / "index.json").open("w") as f:
        json.dump(selected, f)

    if extract_frames:
        expected_frames = [(frames_dir / key).with_suffix(".frames") for key in selected]
        if all(path.exists() for path in expected_frames):
            print(f"Frame blobs already exist in {frames_dir}; skipping extraction.")
        else:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.extract_frames",
                    str(raw_dir),
                    str(frames_dir),
                ],
                check=True,
            )

    exports: dict[str, Path | str] = {"MINECRAFT_VIDEO_DATASET": raw_dir.resolve()}
    if extract_frames:
        exports["AUTOENCODER_DATASET"] = frames_dir.resolve()
    update_env_file(env_path, exports)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download small profiling assets for Brev runs."
    )
    parser.add_argument("--env-path", type=Path, default=Path(".brev_profile_env.sh"))
    parser.add_argument("--latents", action="store_true")
    parser.add_argument("--minecraft-videos", action="store_true")
    parser.add_argument("--minecraft-video-count", type=int, default=3)
    parser.add_argument(
        "--raw-video-dir",
        type=Path,
        default=Path("examples/profile_train_videos"),
    )
    parser.add_argument(
        "--autoencoder-dataset-dir",
        type=Path,
        default=Path("examples/profile_train_frames"),
    )
    parser.add_argument("--extract-frames", action="store_true")
    args = parser.parse_args()

    if args.latents:
        download_latent_assets(args.env_path)
    if args.minecraft_videos:
        download_minecraft_videos(
            args.env_path,
            args.minecraft_video_count,
            args.raw_video_dir,
            args.autoencoder_dataset_dir,
            args.extract_frames,
        )
    if not args.latents and not args.minecraft_videos:
        parser.error("Choose at least one asset type to download.")

    print(args.env_path.read_text(), end="")


if __name__ == "__main__":
    main()
