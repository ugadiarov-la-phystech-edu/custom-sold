from abc import ABC, abstractmethod
from collections import defaultdict, deque
import logging
import numpy as np
import os
import shutil
from sold.data.info import EpisodeDatasetInfo, EpisodeDatasetInfoMixin, Fields, episode_return
import torch
from tqdm import tqdm
from typing import Any
import warnings

logger = logging.getLogger(__name__)
BOOKKEEPING_FILE = "bookkeeping.pt"  # The ring buffer's indices and statistics, next to its .dat files.


class EpisodeDataset(EpisodeDatasetInfoMixin, ABC):
    def __init__(
        self,
        capacity: int,
        batch_size: int,
        sequence_length: int = 1,
        info: EpisodeDatasetInfo | None = None,
        min_episode_length: int = 0,
    ) -> None:
        """min_episode_length: finished episodes with fewer steps are not stored (counted in
        info.num_skipped_episodes), e.g. sequence_length for a replay buffer that could never sample them."""
        info = info or EpisodeDatasetInfo()
        EpisodeDatasetInfoMixin.__init__(self, info=info)
        self.capacity = int(capacity)
        self.batch_size = int(batch_size)
        self.sequence_length = int(sequence_length)
        self.min_episode_length = int(min_episode_length)
        self.current_episodes: defaultdict[int, defaultdict[str, list]] = defaultdict(lambda: defaultdict(list))

        if self.info.fields:
            self._initialize_from_fields(self.info.fields)

    def __repr__(self) -> str:
        summary = (
            f"{self.__class__.__name__}("
            f"\n    num_episodes: {self.num_episodes}"
            f"\n    num_timesteps: {self.num_timesteps}"
        )
        summary += f"\n    fields: {list(self.fields.keys())} \n)" if self.fields else "\n    fields: None\n)"
        return summary

    def _initialize_from_fields(self, fields: Fields) -> None:
        """Used to initialize the episode dataset's storage from fields."""
        pass

    @property
    def current_episode(self) -> defaultdict[str, list]:
        """The unfinished episode of stream 0."""
        return self.current_episodes[0]

    def add_step(self, step_data: dict[str, Any], done: bool = False, stream: int = 0) -> None:
        """Add a step to the unfinished episode of a stream; with done, store that episode (unless it is shorter than
        min_episode_length) and set last_episode_return to its return (the rewards after its first step).

        Args:
            step_data (dict): The step's data.
            done (bool): Whether the episode is done.
            stream (int): Which episode the step belongs to: each of several parallel environments has its own.
        """

        for key, value in step_data.items():
            if isinstance(value, torch.Tensor):
                self.current_episodes[stream][key].append(value.clone().detach())
            else:
                self.current_episodes[stream][key].append(torch.tensor(value))

        if done:
            episode = self.current_episodes.pop(stream)
            if len(next(iter(episode.values()))) >= self.min_episode_length:
                self.add_episode(episode)
                return
            self.last_episode_return = episode_return(episode)
            self.info.num_skipped_episodes += 1
            if self.num_episodes == 0:  # Shown once (the message does not change): nothing can be sampled yet.
                warnings.warn(
                    f"Episodes shorter than min_episode_length={self.min_episode_length} steps are not stored, and "
                    "no episode is stored yet.",
                    stacklevel=2,
                )

    def add_episode(self, episode: dict[str, list]) -> None:
        # If dataset fields are not defined, initialize them from the first episode.
        if not self.info.fields:
            self.info.fields = Fields.from_episode(episode)
            self._initialize_from_fields(self.info.fields)

        # Remove episodes until there is enough space to store the new episode.
        while len(self) + len(next(iter(episode.values()))) > self.capacity:
            self.remove_episode()
            self._update_stats_on_remove()
        self._before_store()

        # Add new episode to storage.
        self.store_episode(episode)
        self._update_stats_on_store(episode)

    def _before_store(self) -> None:
        """Hook between making room for an episode and storing it."""
        pass

    @abstractmethod
    def store_episode(self, episode: dict[str, list]) -> None:
        """Add an episode to the storage.

        Args:
            episode (dict): Episode to append.
        """

        raise NotImplementedError

    @abstractmethod
    def remove_episode(self) -> None:
        """Removes the oldest episode from the storage."""

        raise NotImplementedError

    @abstractmethod
    def sample(self, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        """Sample a batch of sequences from the dataset.

        Returns:
            dict: Batch of sequences.
        """

        raise NotImplementedError


class RingBufferDataset(EpisodeDataset):
    def __init__(
        self,
        capacity: int,
        batch_size: int,
        sequence_length: int = 1,
        info: EpisodeDatasetInfo | None = None,
        save_path: str | None = None,
        min_episode_length: int = 0,
    ) -> None:
        self.save_path = save_path  # Needed by _initialize_from_fields, which the parent may call.
        super().__init__(capacity, batch_size, sequence_length, info, min_episode_length)

        # Indices used to keep track of episodes stored in contiguous memory.
        self.episode_boundaries = deque()
        self.head = 0
        self.tail = 0

    def store_episode(self, episode: dict[str, list]) -> None:
        # Determine place for the new episode.
        start = self.tail
        end = self.tail + len(next(iter(episode.values())))
        self.episode_boundaries.append((start, end))

        # The episode fits in the buffer without wrapping.
        if end <= self.capacity:
            for key, value in episode.items():
                self.ring_buffer[key][start:end] = torch.stack(value).cpu().numpy()

        # The episode wraps around the buffer.
        else:
            split = self.capacity - start
            end %= self.capacity  # Wrap remainder of episode around to the start of the buffer.
            for key, value in episode.items():
                self.ring_buffer[key][start:] = torch.stack(value[:split]).cpu().numpy()
                self.ring_buffer[key][:end] = torch.stack(value[split:]).cpu().numpy()

        # Update tail index.
        self.tail = end % self.capacity

    def remove_episode(self) -> None:
        # Set head index to the start of the second-oldest episode.
        self.head = self.episode_boundaries[1][0] if len(self.episode_boundaries) > 1 else self.tail

        # Remove the oldest episode from the episode boundaries.
        self.episode_boundaries.popleft()

    def sample(self, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        # Get indices of viable episodes.
        if self.sequence_length is None:
            viable_episode_indices = torch.arange(self.num_episodes)
        else:
            viable_episode_indices = torch.tensor(
                [i for i in range(self.num_episodes) if self.episode_lengths[i] >= self.sequence_length]
            )

        # Sample random episodes.
        episode_indices = viable_episode_indices[
            torch.randint(len(viable_episode_indices), (self.batch_size,), generator=generator)
        ]

        # Get tensor of episode boundaries.
        selected_boundaries = torch.tensor([self.episode_boundaries[i] for i in episode_indices])

        # Compute maximum offset that can be used for each sequence.
        max_offsets = (
            torch.remainder(selected_boundaries[:, 1] - selected_boundaries[:, 0], self.capacity) - self.sequence_length
        )
        offsets = ((max_offsets + 1) * torch.rand(self.batch_size, generator=generator)).long()  # 0..max_offset.

        # Sample start indices for each sequence.
        start_indices = selected_boundaries[:, 0] + offsets
        linear_sequence_indices = start_indices.unsqueeze(1) + torch.arange(self.sequence_length)

        # Adjust indices to account for circular buffer.
        sequence_indices = torch.remainder(linear_sequence_indices, self.capacity).numpy()
        return {key: torch.from_numpy(self.ring_buffer[key][sequence_indices]) for key in self.ring_buffer.keys()}

    @property
    def is_empty(self) -> bool:
        if self.num_episodes > 0:
            viable_episode_indices = [
                i for i in range(self.num_episodes) if self.episode_lengths[i] >= self.sequence_length
            ]
            if len(viable_episode_indices) > 0:
                return False
            else:
                warnings.warn(
                    f"Episodes have been stored to the buffer, but none are of sufficient length for sampling "
                    f"sequence length {self.sequence_length}.",
                    stacklevel=2,
                )
        return True

    def _initialize_from_fields(self, fields: Fields, mode: str = "w+") -> None:
        bytes_per_step = 0
        os.makedirs(self.save_path, exist_ok=True)
        self.ring_buffer = {}
        for key, value in fields.items():
            bytes_per_step += value.step_size()
            filename = os.path.join(self.save_path, f"{key}.dat")
            dtype = torch.empty(0).to(value.dtype).numpy().dtype
            self.ring_buffer[key] = np.memmap(filename, dtype=dtype, mode=mode, shape=(self.capacity, *value.shape))

        total_bytes = bytes_per_step * self.capacity
        logger.info("Total estimated replay buffer size (GB): %.2f", total_bytes / 1e9)

    def _before_store(self) -> None:
        # The file never describes the episode about to be written: if the process dies during the write, the file and
        # the .dat files still agree, losing at most that episode.
        self.save_bookkeeping()

    def save_bookkeeping(self) -> None:
        """Write <save_path>/bookkeeping.pt atomically: what load_from_disk_storage needs besides the .dat files."""
        os.makedirs(self.save_path, exist_ok=True)
        bookkeeping = {
            "capacity": self.capacity,
            "info": self.info,
            "head": self.head,
            "tail": self.tail,
            "episode_boundaries": self.episode_boundaries,
        }
        path = os.path.join(self.save_path, BOOKKEEPING_FILE)
        torch.save(bookkeeping, path + ".tmp")
        os.replace(path + ".tmp", path)

    @staticmethod
    def load_bookkeeping(path: str | os.PathLike) -> dict[str, Any]:
        """The bookkeeping saved in the buffer directory path."""
        return torch.load(os.path.join(path, BOOKKEEPING_FILE), weights_only=False)

    def load_from_disk_storage(self, load_path: str | os.PathLike, bookkeeping: dict[str, Any] | None = None) -> None:
        """Copy the buffer files at load_path into save_path and adopt their bookkeeping (read from load_path if not
        given)."""
        bookkeeping = self.load_bookkeeping(load_path) if bookkeeping is None else bookkeeping
        self.capacity = bookkeeping["capacity"]
        self.info = bookkeeping["info"]
        self.head = bookkeeping["head"]
        self.tail = bookkeeping["tail"]
        self.episode_boundaries = bookkeeping["episode_boundaries"]

        os.makedirs(self.save_path, exist_ok=True)
        for key in tqdm(self.info.fields.keys(), desc="Copying EpisodeDataset files"):
            shutil.copyfile(os.path.join(load_path, f"{key}.dat"), os.path.join(self.save_path, f"{key}.dat"))
        self._initialize_from_fields(self.info.fields, mode="r+")
