import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from training.dataset import PackedFaces, ThreadLoader, augment
from training.evaluate import calibration_error
from training.pack_data import pack, source_of


@pytest.fixture
def packed(tmp_path):
    """Ten flat grey pictures; picture i has brightness 20 * i."""
    rows = [
        {"image": {"bytes": cv2.imencode(".png", np.full((40, 40, 3), 20 * i, np.uint8))[1].tobytes(),
                   "path": f"DF40_FF_FS_0123abcd_simswap_{i}.jpg"}, "label": i % 2}
        for i in range(10)
    ]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "raw.parquet")
    pack([tmp_path / "raw.parquet"], 0, tmp_path / "split")
    return tmp_path / "split"


def test_packing_keeps_every_picture_with_its_label(packed):
    data = PackedFaces(packed, 32)
    assert data.labels.tolist() == [1, 0] * 5  # in this source, 0 means fake
    assert set(data.sources) == {"DF40_FF_FS"}
    for i in range(10):
        assert (data[i][0] == 20 * i).all() and data[i][0].shape == (3, 32, 32)


def test_loader_covers_everything_once_and_in_order(packed):
    data = PackedFaces(packed, 32)
    plain = torch.cat([x[:, 0, 0, 0] for x, _ in ThreadLoader(data, 4, threads=3)])
    assert plain.tolist() == [20 * i for i in range(10)]
    shuffled = torch.cat([x[:, 0, 0, 0] for x, _ in ThreadLoader(data, 4, shuffle=True)])
    assert sorted(shuffled.tolist()) == plain.tolist() and shuffled.tolist() != plain.tolist()
    assert [len(x) for x, _ in ThreadLoader(data, 4, drop_last=True)] == [4, 4]


def test_augmentation_repeats_for_the_same_seed_and_epoch_only(photo):
    one, again, other = (augment(photo, np.random.default_rng((0, e, 5))) for e in (0, 0, 1))
    assert np.array_equal(one, again)
    assert one.shape != other.shape or not np.array_equal(one, other)


def test_source_names():
    assert source_of("DF40_FF_FS_6082b7d8_simswap_03366_648.jpg") == "DF40_FF_FS"
    assert source_of("OpenFake_754bf3dc_raw_openfake_fake_10281.jpg") == "OpenFake"


def test_calibration_error():
    y = np.array([0, 1] * 50)
    assert calibration_error(np.full(100, 0.5), y) == pytest.approx(0)
    assert calibration_error(np.full(100, 0.9), y) == pytest.approx(0.4)
