# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any

from nemo_rl.data.datasets.utils import load_dataset_from_path

from nemo_rl.data.datasets.raw_dataset import RawDataset


class DAPOMath17KDataset(RawDataset):
    """Simple wrapper around the DAPO Math 17K dataset with train split."""

    def __init__(
        self,
        data_path: str = "BytedTsinghua-SIA/DAPO-Math-17k",
        split: str = "train",
        **kwargs,
    ) -> None:
        self.task_name = "DAPOMath17K"

        # Load from local path/HF dataset ID.
        try:
            self.dataset = load_dataset_from_path(data_path, split)
        except Exception as e:
            raise RuntimeError(
                "Failed to load DAPOMath17K dataset. In offline mode, either pre-cache "
                "'BytedTsinghua-SIA/DAPO-Math-17k' or pass a local dataset path via "
                "++data.train.data_path=... and ++data.default.data_path=... "
                "(keeping dataset_name=DAPOMath17K)."
            ) from e

        # format the dataset
        self.dataset = self.dataset.map(
            self.format_data,
            remove_columns=self.dataset.column_names,
        )

    def format_data(self, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "messages": [
                {
                    "role": "user",
                    "content": data["prompt"][0]["content"],
                },
                {
                    "role": "assistant",
                    "content": data["reward_model"]["ground_truth"],
                },
            ],
            "task_name": self.task_name,
        }


class DAPOMathAIME2024Dataset(DAPOMath17KDataset):
    def __init__(
        self,
        data_path: str = "BytedTsinghua-SIA/AIME-2024",
        split: str = "train",
        **kwargs,
    ) -> None:
        """Initialize the DAPO Math AIME 2024 dataset with train split."""
        self.task_name = "DAPOMathAIME2024"

        # Load from local path/HF dataset ID.
        try:
            self.dataset = load_dataset_from_path(data_path, split)
        except Exception as e:
            raise RuntimeError(
                "Failed to load DAPOMathAIME2024 dataset. In offline mode, either pre-cache "
                "'BytedTsinghua-SIA/AIME-2024' or pass a local dataset path via "
                "++data.train.data_path=... and ++data.default.data_path=... "
                "(keeping dataset_name=DAPOMathAIME2024)."
            ) from e

        # format the dataset
        self.dataset = self.dataset.map(
            self.format_data,
            remove_columns=self.dataset.column_names,
        )
