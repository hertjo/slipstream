"""Head training picks up after an interruption where it stopped."""
import json
import random

import pytest

from conftest import SMALL
from slipstream.train import offline

pytestmark = pytest.mark.slow


def test_training_resumes_from_its_checkpoint(tmp_path):
    rng = random.Random(0)
    data = tmp_path / "data.jsonl"
    with data.open("w") as f:
        for _ in range(48):                          # 32 are held out for the curves, 16 train
            f.write(json.dumps({"prompt": [rng.randrange(1000, 5000) for _ in range(8)],
                                "response": [rng.randrange(1000, 5000) for _ in range(24)]}) + "\n")
    args = ["--target", SMALL, "--data", str(data), "--out", str(tmp_path / "head"), "--epochs", "1",
            "--accumulate", "4", "--checkpoint-minutes", "0"]

    offline.main(args + ["--max-updates", "2"])      # interrupted after 2 of 4 updates
    log = json.loads((tmp_path / "head" / "train.json").read_text())
    assert log["next_update"] == 2 and not (tmp_path / "head" / "head.safetensors").exists()

    offline.main(args)                               # the same command again
    log = json.loads((tmp_path / "head" / "train.json").read_text())
    assert log["next_update"] == 4 and log["resumed_at"] == [2]
    assert [row["update"] for row in log["curve"]] == [0, 1, 3]      # no update measured twice
    assert (tmp_path / "head" / "head.safetensors").exists()
