import pandas as pd
import pytest

from loganomaly.data.hdfs import (
    extract_block_ids,
    is_sampled,
    iter_records,
    load_labels,
    parse_line,
)

LINE = (
    "081109 203615 148 INFO dfs.DataNode$PacketResponder: "
    "PacketResponder 1 for block blk_38865049064139660 terminating"
)


def test_parse_line_header() -> None:
    rec = parse_line(LINE, 7)
    assert rec is not None
    assert (rec.line_no, rec.date, rec.time, rec.pid) == (7, "081109", "203615", 148)
    assert rec.level == "INFO"
    assert rec.component == "dfs.DataNode$PacketResponder"
    assert rec.content.startswith("PacketResponder 1")
    assert rec.block_ids == ("blk_38865049064139660",)


def test_parse_line_rejects_garbage() -> None:
    assert parse_line("not a log line", 0) is None


def test_extract_block_ids_unique_and_negative() -> None:
    text = "blk_-12 copied to blk_34 and again blk_-12"
    assert extract_block_ids(text) == ("blk_-12", "blk_34")


def test_sampling_is_deterministic_and_roughly_proportional() -> None:
    ids = [f"blk_{i}" for i in range(20_000)]
    picked = [b for b in ids if is_sampled(b, 0.1)]
    assert picked == [b for b in ids if is_sampled(b, 0.1)]
    assert 0.08 < len(picked) / len(ids) < 0.12
    assert all(is_sampled(b, 1.0) for b in ids[:100])


def test_iter_records_restricts_blocks_to_sample(synthetic_dataset) -> None:
    log_path, _, _ = synthetic_dataset
    for rec in iter_records(log_path, sample_frac=0.2):
        assert rec.block_ids
        assert all(is_sampled(b, 0.2) for b in rec.block_ids)


def test_load_labels(tmp_path) -> None:
    path = tmp_path / "labels.csv"
    path.write_text("BlockId,Label\nblk_1,Normal\nblk_2,Anomaly\n")
    labels = load_labels(path)
    assert labels.to_dict() == {"blk_1": 0, "blk_2": 1}


def test_load_labels_rejects_unknown_values(tmp_path) -> None:
    path = tmp_path / "labels.csv"
    pd.DataFrame({"BlockId": ["blk_1"], "Label": ["Maybe"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Unexpected label"):
        load_labels(path)
