"""scripts/rebuild_replay_buffer_bookkeeping.py with a buffer of static instructions."""

import pytest
from scripts import rebuild_replay_buffer_bookkeeping as rebuild
from sold.data.ring_buffer import RingBufferDataset
from tests.conftest import add_episode, make_episode
import torch


def _buffer(tmp_path, instruction: bool):
    buffer = RingBufferDataset(20, batch_size=2, sequence_length=3, save_path=str(tmp_path))
    for index in range(3):
        episode = make_episode(5, start=10 * index)
        if instruction:
            episode["instruction"] = [torch.tensor([352, 646 + index, 0, 0])] * 5
        add_episode(buffer, episode)
    return buffer


@pytest.mark.parametrize("instruction", [False, True])
def test_rebuilt_bookkeeping_keeps_every_field(tmp_path, instruction):
    buffer = _buffer(tmp_path, instruction)
    memmaps = rebuild.open_memmaps(str(tmp_path), 20)
    result = rebuild.rebuild(memmaps, 20, episode_length=5)
    assert result["info"].fields == buffer.info.fields
    assert list(result["episode_boundaries"]) == list(buffer.episode_boundaries)
    restored = RingBufferDataset(20, batch_size=2, sequence_length=3, save_path=str(tmp_path / "copy"))
    bookkeeping = {key: result[key] for key in ("capacity", "info", "head", "tail", "episode_boundaries")}
    restored.load_from_disk_storage(str(tmp_path), bookkeeping)
    assert set(restored.sample()) == {"obs", "action", "reward"} | ({"instruction"} if instruction else set())


def test_instruction_rows_must_be_int64(tmp_path):
    _buffer(tmp_path, instruction=True)
    with open(tmp_path / "instruction.dat", "ab") as file:
        file.write(b"\0" * 80)  # 36 bytes per row: not int64 ids.
    with pytest.raises(ValueError, match="instruction.dat size"):
        rebuild.open_memmaps(str(tmp_path), 20)
