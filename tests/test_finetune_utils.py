import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import finetune  # noqa: E402


def test_class_weights_are_balanced():
    w = finetune.class_weights(np.array([0, 0, 0, 1]), 2)
    assert torch.allclose(w, torch.tensor([4 / 6, 4 / 2]))  # n / (k * count)


def test_make_batch_pads_to_longest():
    ids = [np.array([5, 6, 7], dtype=np.int32), np.array([8], dtype=np.int32)]
    x, m, y = finetune.make_batch(ids, np.array([1, 0]), np.array([0, 1]), 0, "cpu")
    assert x.tolist() == [[5, 6, 7], [8, 0, 0]] and m.tolist() == [[1, 1, 1], [1, 0, 0]] and y.tolist() == [1, 0]
