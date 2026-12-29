# SPDX-License-Identifier: Apache-2.0

import json
import logging
import tempfile
import unittest
from pathlib import Path

from BeingH.dataset.datasets.vla_dataset import LeRobotIterableDataset


class FrameSamplingTest(unittest.TestCase):
    def test_epoch_reset_rebuilds_the_same_index_on_each_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            meta = root / "meta"
            meta.mkdir()
            info = {
                "data_path": "{episode_index}.parquet",
                "video_path": "video.mp4",
                "chunks_size": 1000,
            }
            (meta / "info.json").write_text(json.dumps(info))
            stats = {
                key: {field: [0.0] * size for field in ("min", "max", "mean", "std", "q01", "q99")}
                for key, size in (("observation.state", 8), ("action", 7))
            }
            (meta / "stats.json").write_text(json.dumps(stats))
            with (meta / "episodes.jsonl").open("w") as episodes:
                for i, length in enumerate([1, 2, 9, 10, 11, 12, 13, 14]):
                    (root / f"{i}.parquet").touch()
                    print(json.dumps({"episode_index": i, "length": length}), file=episodes)

            ranks = [
                LeRobotIterableDataset(
                    dataset_name="test",
                    data_config_names=["libero_nonorm"],
                    dataset_path_list=[root.as_posix()],
                    embodiment_tags=["new_embodiment"],
                    vit_transform_args={},
                    template_name="being_h0",
                    logger=logging.getLogger(__name__),
                    num_used_frames_per_dataset=[-1],
                    frame_step_size=[3],
                    world_size=2,
                    local_rank=rank,
                )
                for rank in range(2)
            ]
            initial = list(ranks[0].all_steps)
            for dataset in ranks:
                dataset.set_epoch(43, reset_sample=True)

            self.assertEqual(len({path for _, path, _ in initial}), 8)
            self.assertNotEqual(ranks[0].all_steps, initial)
            self.assertEqual(ranks[0].all_steps, ranks[1].all_steps)
            indices = [i for dataset in ranks for i in dataset.episode_idxs_per_rank]
            self.assertCountEqual(indices, range(len(initial)))

            ranks[0].set_epoch(43, reset_sample=True)
            self.assertEqual(ranks[0].all_steps, ranks[1].all_steps)
