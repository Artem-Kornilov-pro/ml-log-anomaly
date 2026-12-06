"""Synthetic HDFS-like logs for tests and a dataset-free demo.

Message templates mirror the real HDFS_v1 templates; the *mix* of events per block is
generated. Results on synthetic data say nothing about real-world quality: use them only to
check that the pipeline runs end to end.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

BLOCK_SIZE = 67108864

Event = tuple[float, str, str, str]  # (offset seconds, level, component, content)
Builder = Callable[["_Ctx"], list[Event]]


@dataclass
class _Ctx:
    rng: random.Random
    blk: str

    def ip(self) -> str:
        return f"10.250.{self.rng.randint(0, 19)}.{self.rng.randint(1, 254)}"

    def port(self) -> int:
        return self.rng.randint(32768, 60999)

    def task_path(self) -> str:
        job = f"200811092030_{self.rng.randint(1, 9):04d}"
        part = self.rng.randint(0, 2000)
        return f"/user/root/rand/_temporary/_task_{job}_m_{part:06d}_0/part-{part:05d}"


def _write_pipeline(c: _Ctx, replicas: int = 3, received: int | None = None) -> list[Event]:
    ips = [c.ip() for _ in range(replicas)]
    received = replicas if received is None else received
    ev: list[Event] = [
        (
            0.0,
            "INFO",
            "dfs.FSNamesystem",
            f"BLOCK* NameSystem.allocateBlock: {c.task_path()}. {c.blk}",
        ),
    ]
    for i, ip in enumerate(ips):
        ev.append(
            (
                0.1 + i * 0.05,
                "INFO",
                "dfs.DataNode$DataXceiver",
                f"Receiving block {c.blk} src: /{ip}:{c.port()} dest: /{ip}:50010",
            )
        )
    for i, ip in enumerate(ips[:received]):
        t = 1.0 + i * 0.2 + c.rng.random()
        ev.append(
            (
                t,
                "INFO",
                "dfs.DataNode$PacketResponder",
                f"PacketResponder {replicas - 1 - i} for block {c.blk} terminating",
            )
        )
        ev.append(
            (
                t + 0.01,
                "INFO",
                "dfs.DataNode$PacketResponder",
                f"Received block {c.blk} of size {BLOCK_SIZE} from /{ip}",
            )
        )
        ev.append(
            (
                t + 0.5,
                "INFO",
                "dfs.FSNamesystem",
                "BLOCK* NameSystem.addStoredBlock: blockMap updated: "
                f"{ip}:50010 is added to {c.blk} size {BLOCK_SIZE}",
            )
        )
    return ev


def _maybe_tail(c: _Ctx, ev: list[Event]) -> list[Event]:
    """Benign follow-ups that also appear in normal HDFS sessions."""
    t = max(e[0] for e in ev)
    if c.rng.random() < 0.3:
        ev.append((t + 60, "INFO", "dfs.DataBlockScanner", f"Verification succeeded for {c.blk}"))
    if c.rng.random() < 0.08:
        ip = c.ip()
        ev.append(
            (
                t + 5,
                "WARN",
                "dfs.DataNode",
                f"{ip}:50010:Got exception while serving {c.blk} to /{c.ip()}:",
            )
        )
    if c.rng.random() < 0.5:
        ip = c.ip()
        ev.append(
            (
                t + 300,
                "INFO",
                "dfs.FSNamesystem",
                f"BLOCK* NameSystem.delete: {c.blk} is added to invalidSet of {ip}:50010",
            )
        )
        ev.append(
            (
                t + 302,
                "INFO",
                "dfs.FSDataset",
                f"Deleting block {c.blk} file /mnt/hadoop/dfs/data/current/subdir7/{c.blk}",
            )
        )
    return ev


def normal(c: _Ctx) -> list[Event]:
    return _maybe_tail(c, _write_pipeline(c))


def write_exception(c: _Ctx) -> list[Event]:
    ev = _write_pipeline(c, received=c.rng.randint(0, 2))
    t = 2.0
    ev += [
        (
            t,
            "INFO",
            "dfs.DataNode$DataXceiver",
            f"Exception in receiveBlock for block {c.blk} java.io.IOException: "
            "Connection reset by peer",
        ),
        (
            t + 0.01,
            "INFO",
            "dfs.DataNode$DataXceiver",
            f"writeBlock {c.blk} received exception java.io.IOException: Connection reset by peer",
        ),
        (
            t + 0.02,
            "INFO",
            "dfs.DataNode$PacketResponder",
            f"PacketResponder {c.blk} 1 Exception java.io.IOException: Broken pipe",
        ),
        (
            t + 0.03,
            "INFO",
            "dfs.DataNode$PacketResponder",
            f"PacketResponder 1 for block {c.blk} Interrupted.",
        ),
    ]
    return ev


def delete_error(c: _Ctx) -> list[Event]:
    ev = _write_pipeline(c)
    t = max(e[0] for e in ev) + 300
    ev += [
        (
            t,
            "INFO",
            "dfs.FSNamesystem",
            f"BLOCK* NameSystem.delete: {c.blk} is added to invalidSet of {c.ip()}:50010",
        ),
        (
            t + 2,
            "WARN",
            "dfs.FSDataset",
            f"Unexpected error trying to delete block {c.blk}. BlockInfo not found in volumeMap.",
        ),
    ]
    return ev


def redundant_store(c: _Ctx) -> list[Event]:
    ev = _write_pipeline(c)
    t = max(e[0] for e in ev) + 1
    ev.append(
        (
            t,
            "INFO",
            "dfs.FSNamesystem",
            "BLOCK* NameSystem.addStoredBlock: Redundant addStoredBlock request received "
            f"for {c.blk} on {c.ip()}:50010 size {BLOCK_SIZE}",
        )
    )
    return _maybe_tail(c, ev)


def orphan_block(c: _Ctx) -> list[Event]:
    ip = c.ip()
    return [
        (
            0.0,
            "INFO",
            "dfs.DataNode$DataXceiver",
            f"Receiving block {c.blk} src: /{ip}:{c.port()} dest: /{ip}:50010",
        ),
        (
            1.0,
            "INFO",
            "dfs.DataNode$PacketResponder",
            f"Received block {c.blk} of size {BLOCK_SIZE} from /{ip}",
        ),
        (
            1.5,
            "INFO",
            "dfs.FSNamesystem",
            f"BLOCK* NameSystem.addStoredBlock: addStoredBlock request received for {c.blk} "
            f"on {ip}:50010 size {BLOCK_SIZE} But it does not belong to any file.",
        ),
    ]


def incomplete_replication(c: _Ctx) -> list[Event]:
    """Subtle anomaly: nothing fails loudly, only one of three replicas completes."""
    return _write_pipeline(c, received=1)


ANOMALY_KINDS: dict[str, Builder] = {
    "write_exception": write_exception,
    "delete_error": delete_error,
    "redundant_store": redundant_store,
    "orphan_block": orphan_block,
    "incomplete_replication": incomplete_replication,
}


def generate(
    log_path: Path,
    labels_path: Path,
    n_blocks: int = 3000,
    anomaly_rate: float = 0.03,
    seed: int = 7,
) -> dict[str, str]:
    """Write a synthetic ``HDFS.log`` and ``anomaly_label.csv``.

    Returns ``block_id -> kind`` (``"normal"`` or an anomaly kind) for inspection in tests.
    """
    rng = random.Random(seed)
    start = datetime(2008, 11, 9, 20, 30)
    window_s = max(3600, n_blocks * 2)
    kinds: dict[str, str] = {}
    lines: list[tuple[datetime, int, str]] = []
    anomaly_names = list(ANOMALY_KINDS)

    for i in range(n_blocks):
        blk = f"blk_{rng.choice(['', '-'])}{rng.randint(10**17, 10**19 - 1)}"
        if rng.random() < anomaly_rate:
            kind = rng.choice(anomaly_names)
            events = ANOMALY_KINDS[kind](_Ctx(rng, blk))
        else:
            kind = "normal"
            events = normal(_Ctx(rng, blk))
        kinds[blk] = kind
        t0 = start + timedelta(seconds=window_s * i / n_blocks)
        for offset, level, component, content in events:
            ts = t0 + timedelta(seconds=offset)
            pid = rng.randint(13, 35000)
            line = f"{ts:%y%m%d %H%M%S} {pid} {level} {component}: {content}"
            lines.append((ts, len(lines), line))

    lines.sort()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(line for _, _, line in lines) + "\n", encoding="utf-8")

    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with labels_path.open("w", encoding="utf-8") as fh:
        fh.write("BlockId,Label\n")
        for blk, kind in kinds.items():
            fh.write(f"{blk},{'Normal' if kind == 'normal' else 'Anomaly'}\n")
    return kinds
