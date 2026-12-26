"""
Base class for all Tasks.
A Task is basically a dataset of conversations, together with some
metadata and often also evaluation criteria.
Example tasks: MMLU, ARC-Easy, ARC-Challenge, GSM8K, HumanEval, SmolTalk.
"""

import os
import json
import random
from functools import lru_cache
from pathlib import Path
import urllib.request
from urllib.parse import quote

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from nanochat.common import get_base_dir

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
HTTP_HEADERS = {"User-Agent": "nanochat-dataset-loader/1.0"}


class HubDataset:
    """
    Minimal stand-in for a HuggingFace datasets Dataset: wraps a pyarrow
    Table and offers lazy row access and a seeded shuffle.
    """

    def __init__(self, table, permutation=None):
        self.table = table
        self.permutation = permutation

    def __len__(self):
        return self.table.num_rows

    def shuffle(self, seed):
        # matches datasets.Dataset.shuffle(seed=seed) exactly, row order comes out identical
        permutation = np.random.default_rng(seed).permutation(len(self))
        return HubDataset(self.table, permutation)

    def __getitem__(self, index):
        physical_index = index if self.permutation is None else int(self.permutation[index])
        row = {column: self.table[column][physical_index].as_py() for column in self.table.column_names}
        return row


def local_shards(repo_id, subset, split, folder):
    """Use the nanochat cache first, then an existing Hugging Face snapshot."""
    manifest = folder / "manifest.json"
    if manifest.exists():
        names = json.loads(manifest.read_text(encoding="utf-8"))
        paths = [folder / name for name in names]
        if paths and all(path.is_file() for path in paths):
            return paths
    elif folder.exists():
        files = sorted(folder.glob("*.parquet"))
        if files and not (folder / "manifest.json.lock").exists():
            return files

    home = Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser()
    repo = Path(os.getenv("HF_HUB_CACHE", home / "hub")) / ("datasets--" + repo_id.replace("/", "--"))
    ref = repo / "refs" / "main"
    if ref.is_file():
        snapshot = repo / "snapshots" / ref.read_text().strip()
        candidates = snapshot.rglob("*.parquet")
        files = sorted(path for path in candidates
                       if (subset == "default" or subset in path.relative_to(snapshot).parts)
                       and (path.stem == split or path.name.startswith(split + "-")))
        # A Hub snapshot can contain only the shards requested by another job.
        for path in files:
            if not path.is_file():
                return []
            count = path.stem.partition("-of-")[2]
            if count.isdigit() and int(count) != len(files):
                return []
        return files
    return []


@lru_cache(maxsize=16)
def read_shards(paths):
    if os.environ.get("RANK", "0") == "0":
        print(f"Using {len(paths)} local shard(s): {paths[0]}")
    return pa.concat_tables([pq.ParquetFile(path).read() for path in paths])


def load_hub_dataset(repo_id, subset="default", split="train"):
    """
    Minimal stand-in for HuggingFace datasets.load_dataset(repo_id, subset, split=split).
    Every dataset on the hub has an auto-generated parquet export. We list the parquet
    shards via the hub API, download them (once) into the local cache directory, and
    read them with pyarrow. Under torchrun, only one rank downloads, the others wait.
    """
    base_dir = get_base_dir()
    slug = repo_id.replace("/", "--")
    root = Path(os.getenv("NANOCHAT_TASK_DATA", os.path.join(base_dir, "task_data"))).expanduser()
    shards_dir = root / slug / subset / split
    local = local_shards(repo_id, subset, split, shards_dir)
    if local:
        return HubDataset(read_shards(tuple(local)))
    if os.getenv("NANOCHAT_OFFLINE_TASKS") == "1" or os.getenv("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}:
        raise FileNotFoundError(f"Missing local {repo_id}/{subset}/{split}. Checked {shards_dir} and HF_HUB_CACHE.")
    # the manifest is written last, so its existence means the download completed
    manifest_path = os.path.join(shards_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        os.makedirs(shards_dir, exist_ok=True)
        with FileLock(manifest_path + ".lock"):
            # only a single rank acquires the lock and downloads, the others block
            # here and then skip the download because they recheck the manifest
            if not os.path.exists(manifest_path):
                listing_url = f"{HF_ENDPOINT}/api/datasets/{repo_id}/tree/main?recursive=true"
                listing_request = urllib.request.Request(listing_url, headers=HTTP_HEADERS)
                with urllib.request.urlopen(listing_request) as response:
                    entries = json.loads(response.read())
                parquet_paths = []
                for entry in entries:
                    if entry.get("type") != "file" or not entry["path"].endswith(".parquet"):
                        continue
                    path_parts = entry["path"].split("/")
                    filename = path_parts[-1]
                    has_split = split == filename.removesuffix(".parquet") or filename.startswith(f"{split}-")
                    has_subset = subset == "default" or subset in path_parts
                    if has_split and has_subset:
                        parquet_paths.append(entry["path"])
                if not parquet_paths:
                    raise RuntimeError(f"No parquet files found for {repo_id} subset={subset!r} split={split!r}")
                shard_urls = [
                    f"{HF_ENDPOINT}/datasets/{repo_id}/resolve/main/{quote(path, safe='/')}"
                    for path in sorted(parquet_paths)
                ]
                filenames = []
                for shard_index, shard_url in enumerate(shard_urls):
                    filename = f"{shard_index:05d}.parquet"
                    print(f"Downloading {shard_url} ...")
                    shard_request = urllib.request.Request(shard_url, headers=HTTP_HEADERS)
                    with urllib.request.urlopen(shard_request) as response:
                        content = response.read()
                    with open(os.path.join(shards_dir, filename), "wb") as f:
                        f.write(content)
                    filenames.append(filename)
                with open(manifest_path, "w") as f:
                    json.dump(filenames, f)
    with open(manifest_path, "r") as f:
        filenames = json.load(f)
    shard_paths = [os.path.join(shards_dir, filename) for filename in filenames]
    return HubDataset(read_shards(tuple(Path(path) for path in shard_paths)))


class Task:
    """
    Base class of a Task. Allows for lightweight slicing of the underlying dataset.
    """

    def __init__(self, start=0, stop=None, step=1):
        # allows a lightweight logical view over a dataset
        assert start >= 0, f"Start must be non-negative, got {start}"
        assert stop is None or stop >= start, f"Stop should be greater than or equal to start, got {stop} and {start}"
        assert step >= 1, f"Step must be strictly positive, got {step}"
        self.start = start
        self.stop = stop # could be None here
        self.step = step

    @property
    def eval_type(self):
        # one of 'generative' | 'categorical'
        raise NotImplementedError

    def num_examples(self):
        raise NotImplementedError

    def get_example(self, index):
        raise NotImplementedError

    def __len__(self):
        start = self.start
        stop = self.num_examples() if self.stop is None else self.stop
        step = self.step
        span = stop - start
        num = (span + step - 1) // step # ceil_div(span, step)
        assert num >= 0, f"Negative number of examples???: {num}" # prevent footguns
        return num

    def __getitem__(self, index: int):
        assert isinstance(index, int), f"Index must be an integer, got {type(index)}"
        physical_index = self.start + index * self.step
        conversation = self.get_example(physical_index)
        return conversation

    def evaluate(self, problem, completion):
        raise NotImplementedError


class TaskMixture(Task):
    """
    For SFT Training it becomes useful to train on a mixture of datasets.
    Fun trick: if you wish to oversample any task, just pass it in multiple times in the list.
    """

    def __init__(self, tasks, **kwargs):
        super().__init__(**kwargs)
        # tasks is a list of Task objects
        self.tasks = tasks
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)
        # Build list of all (task_idx, local_idx) pairs
        self.index_map = []
        for task_idx, task_length in enumerate(self.lengths):
            for local_idx in range(task_length):
                self.index_map.append((task_idx, local_idx))
        # Deterministically shuffle to mix tasks throughout training
        rng = random.Random(42)
        rng.shuffle(self.index_map)
        # Note: this is not the most elegant or best solution, but it's ok for now

    def num_examples(self):
        return self.num_conversations

    def get_example(self, index):
        """
        Access conversations according to a deterministic shuffle of all examples.
        This ensures tasks are mixed throughout training, regardless of dataset size.
        """
        assert 0 <= index < self.num_conversations, f"Index {index} out of range for mixture with {self.num_conversations} conversations"
        task_idx, local_idx = self.index_map[index]
        return self.tasks[task_idx][local_idx]


class TaskSequence(Task):
    """
    For SFT Training sometimes we want to sequentially train on a list of tasks.
    This is useful for cases that require a training curriculum.
    """

    def __init__(self, tasks, **kwargs):
        super().__init__(**kwargs)
        self.tasks = tasks
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)

    def num_examples(self):
        return self.num_conversations

    def get_example(self, index):
        assert 0 <= index < self.num_conversations, f"Index {index} out of range for sequence with {self.num_conversations} conversations"
        for task_idx, task_length in enumerate(self.lengths):
            if index < task_length:
                return self.tasks[task_idx][index]
            index -= task_length


def render_mc(question, letters, choices):
    """
    The common multiple choice rendering format we will use.

    Note two important design decisions:
    1)
    Bigger models don't care as much, but smaller models prefer to have
    the letter *after* the choice, which results in better binding.
    2)
    There is no whitespace between the delimiter (=) and the letter.
    This is actually critical because the tokenizer has different token ids
    for " A" vs. "A". The assistant responses will be just the letter itself,
    i.e. "A", so it is important that here in the prompt it is the exact same
    token, i.e. "A" with no whitespace before it. Again, bigger models don't care
    about this too much, but smaller models do care about some of these details.
    """
    query = f"Multiple Choice question: {question}\n"
    query += "".join([f"- {choice}={letter}\n" for letter, choice in zip(letters, choices)])
    query += "\nRespond only with the letter of the correct answer."
    return query


if __name__ == "__main__":
    # very lightweight test of slicing
    from tasks.mmlu import MMLU

    ds = MMLU(subset="all", split="auxiliary_train")
    print("Length of MMLU: ", len(ds))
    ex = ds[5]
    print("5th example: ", ex)

    ds = MMLU(subset="all", split="auxiliary_train", start=5, stop=10)
    print("Length of sliced MMLU[5:10]: ", len(ds))
    print("0th example of sliced MMLU: ", ds[0])

    print("They match: ", ex == ds[0])
