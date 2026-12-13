import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


class Store:
    """Private HF dataset repo holding programs, inputs and statements."""

    def __init__(self, repo_id: str, token: str | None = None):
        self.repo_id = repo_id
        self.token = token or os.environ.get("HF_TOKEN")

    def pull(self, patterns: list[str], dest: Path) -> Path:
        path = snapshot_download(
            repo_id=self.repo_id,
            repo_type="dataset",
            allow_patterns=patterns,
            local_dir=str(dest),
            token=self.token,
        )
        return Path(path)

    def push(self, local: Path, path_in_repo: str, message: str) -> None:
        api = HfApi(token=self.token)
        local = Path(local)
        if local.is_dir():
            api.upload_folder(
                repo_id=self.repo_id,
                repo_type="dataset",
                folder_path=local,
                path_in_repo=path_in_repo,
                commit_message=message,
            )
        else:
            api.upload_file(
                repo_id=self.repo_id,
                repo_type="dataset",
                path_or_fileobj=local,
                path_in_repo=path_in_repo,
                commit_message=message,
            )

    def exists(self, path_in_repo: str) -> bool:
        return HfApi(token=self.token).file_exists(
            repo_id=self.repo_id, filename=path_in_repo, repo_type="dataset"
        )
