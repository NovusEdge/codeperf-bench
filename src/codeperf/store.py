import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


class Store:
    """Private HF dataset repo holding programs, inputs and statements."""

    def __init__(self, repo_id: str, token: str | None = None):
        self.repo_id = repo_id
        self.token = token or os.environ.get("HF_TOKEN")
        self._checked_private = False

    def pull(self, patterns: list[str], dest: Path) -> Path:
        path = snapshot_download(
            repo_id=self.repo_id,
            repo_type="dataset",
            allow_patterns=patterns,
            local_dir=str(dest),
            token=self.token,
        )
        return Path(path)

    def _require_private(self, api: HfApi) -> None:
        """The repo id comes from workflow free text; a typo or a public repo would publish every program and label.
        Repos are never created from code, so a missing repo raises here too."""
        if self._checked_private:
            return
        if api.repo_info(self.repo_id, repo_type="dataset").private is not True:
            raise RuntimeError(f"refusing to push: dataset repo {self.repo_id} is not private")
        self._checked_private = True

    def push(self, local: Path, path_in_repo: str, message: str) -> None:
        api = HfApi(token=self.token)
        self._require_private(api)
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
