import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def list_task_files(repo_id: str, task_id: str, include: list[str]) -> list[str]:
    prefixes = []
    if "task_info" in include:
        prefixes.append(f"task_info/task_{task_id}.json")
    if "observations" in include:
        prefixes.append(f"observations/{task_id}/")
    if "parameters" in include:
        prefixes.append("parameters/")
    if "proprio_stats" in include:
        prefixes.append("proprio_stats/")

    api = HfApi()
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")

    matched = []
    for path in all_files:
        for prefix in prefixes:
            if path == prefix or path.startswith(prefix):
                matched.append(path)
                break
    return matched


def download_files(repo_id: str, files: list[str], dest_root: Path, token: str | None) -> None:
    dest_root.mkdir(parents=True, exist_ok=True)
    for path in files:
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=path,
            token=token,
            local_dir=str(dest_root),
            local_dir_use_symlinks=False,
        )
        print(f"Downloaded: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AgiBotWorld-Beta task data.")
    parser.add_argument("--task_id", required=True, help="Task ID, e.g. 327")
    parser.add_argument("--dest_root", required=True, help="Local root dir to save data")
    parser.add_argument("--token", default=None, help="HF token if required")
    parser.add_argument(
        "--include",
        default="task_info,observations",
        help="Comma-separated parts: task_info,observations,parameters,proprio_stats",
    )
    parser.add_argument(
        "--repo_id",
        default="agibot-world/AgiBotWorld-Beta",
        help="HF dataset repo id",
    )

    args = parser.parse_args()
    include = [item.strip() for item in args.include.split(",") if item.strip()]

    files = list_task_files(args.repo_id, args.task_id, include)
    if not files:
        print("No files matched. Check task_id and include settings.")
        return

    print(f"Matched {len(files)} files. Starting download...")
    download_files(args.repo_id, files, Path(args.dest_root), args.token)
    print("Done.")


if __name__ == "__main__":
    main()
