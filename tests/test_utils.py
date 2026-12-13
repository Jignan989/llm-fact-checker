import pytest
import torch

from factcheck.utils import CheckpointWriter, adaptive_batches


def test_checkpoint_resume_and_fingerprint(tmp_path) -> None:
    path = tmp_path / "predictions.jsonl"
    writer = CheckpointWriter(path, "first")
    writer.append([{"id": "1"}])
    with path.open("ab") as output:
        output.write(b'{"id')
    resumed = CheckpointWriter(path, "first")
    resumed.append([{"id": "2"}])
    assert CheckpointWriter(path, "first").rows == [{"id": "1"}, {"id": "2"}]
    with pytest.raises(ValueError, match="different settings"):
        CheckpointWriter(path, "different")


def test_batch_halving_retries_same_items() -> None:
    def run(batch):
        if len(batch) > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return [value * 2 for value in batch]

    assert adaptive_batches([1, 2, 3, 4, 5], 4, run) == [2, 4, 6, 8, 10]
