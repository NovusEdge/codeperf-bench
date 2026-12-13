import hashlib
from typing import Literal


def assign_split(problem_id: str, dev_share: float = 0.3) -> Literal["dev", "test"]:
    """Hash-based so the split never depends on which problems a run happens to select."""
    bucket = int(hashlib.sha256(problem_id.encode()).hexdigest(), 16) % 1000
    return "dev" if bucket < dev_share * 1000 else "test"
