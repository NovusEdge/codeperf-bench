import subprocess

import yaml

from codeperf.schema import REPO

SOURCE_EXT = {
    ".cpp",
    ".cc",
    ".cxx",
    ".c",
    ".py",
    ".in",
    ".out",
    ".txt",
    ".parquet",
    ".jsonl",
}
ALLOWED_PY_DIRS = ("src/", "tests/", "gpu/")


def tracked():
    return subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split()


def test_repo_holds_no_dataset_files():
    for f in tracked():
        assert not f.startswith(("data/", "results/", "codeperf-data/")), f
        ext = "." + f.rsplit(".", 1)[-1] if "." in f else ""
        if ext in SOURCE_EXT and not f.startswith("tests/fixtures/toy/"):
            assert ext == ".py" and f.startswith(ALLOWED_PY_DIRS), f


def test_jobs_that_run_the_toolchain_image_can_pull_it():
    # The GHCR package is private: a job that starts the image without a login fails at `docker pull`.
    for wf in (REPO / ".github/workflows").glob("*.yml"):
        for name, job in yaml.safe_load(wf.read_text())["jobs"].items():
            steps = "\n".join(str(s) for s in job["steps"])
            uses_image = "--executor docker" in steps or (
                "codeperf.fresh.inputs prepare" in steps and "--local" not in steps
            )
            if uses_image:
                assert "docker/login-action" in steps, (wf.name, name)
                assert job.get("permissions", {}).get("packages") == "read", (wf.name, name)


def test_workflow_rules():
    for wf in (REPO / ".github/workflows").glob("*.yml"):
        text = wf.read_text()
        doc = yaml.safe_load(text)
        triggers = doc.get(True) or doc.get(
            "on"
        )  # PyYAML reads the bare key `on` as True
        assert "upload-artifact" not in text and "pull_request_target" not in text, (
            wf.name
        )
        for job in doc["jobs"].values():
            assert job["runs-on"] in ("ubuntu-latest", "ubuntu-24.04"), wf.name
        if wf.name != "test.yml" and wf.name != "image.yml":
            assert set(triggers) == {"workflow_dispatch"}, wf.name
