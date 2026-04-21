import json
import logging
import os
import pickle
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import sys

from jax._src.lax.lax import outfeed_p
sys.path.append("/home/yzy/train_repos/openpi/src")
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download
from openpi_client.websocket_client_policy import WebsocketClientPolicy


import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torchvision.utils import save_image

# from model.modeling_spirit_vla import SpiritVLAPolicy
from .task_info import TASK_INFO, TASKS_USE_LESS_CHUNK_SIZE
import io
from PIL import Image

logger = logging.getLogger(__name__)


def _img_byte_to_tensor(img_byte, target_size_for_PIL=(320, 240)):
    img = Image.open(io.BytesIO(img_byte)).convert("RGB").resize(target_size_for_PIL, Image.BILINEAR)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0


def _post_process_action(action_np, state_np, robot_type, used_chunk_size, raw_embodiment_stats):
    result_list = []
    if raw_embodiment_stats is not None:
        left_gripper_min, left_gripper_max = (
            raw_embodiment_stats[robot_type]["action"]["min"][6],
            raw_embodiment_stats[robot_type]["action"]["max"][6],
        )
        right_gripper_min, right_gripper_max = (
            raw_embodiment_stats[robot_type]["action"]["min"][13],
            raw_embodiment_stats[robot_type]["action"]["max"][13],
        )
    eps = 1e-8

    for i in range(min(action_np.shape[0], used_chunk_size)):
        action_i = action_np[i]

        if robot_type == "ARX5":
            target_xyz = action_i[:3] + state_np[:3]
            taget_rot = (Rotation.from_rotvec(action_i[3:6]) * Rotation.from_rotvec(state_np[3:6])).as_rotvec()
            target_euler = Rotation.from_rotvec(taget_rot).as_euler("xyz", degrees=False)
            target_gripper = action_i[6].item()
            if raw_embodiment_stats is not None:
                target_gripper = target_gripper / 0.1 * (left_gripper_max - left_gripper_min + eps) + left_gripper_min

            list_i = target_xyz.tolist() + target_euler.tolist() + [target_gripper]
        elif robot_type == "UR5":
            target_joint = action_i[:6] + state_np[:6]
            target_gripper = 0.1 - action_i[6].item()
            if raw_embodiment_stats is not None:
                target_gripper = target_gripper / 0.1 * (left_gripper_max - left_gripper_min + eps) + left_gripper_min
            else:
                target_gripper = target_gripper / 0.1 * 255

            list_i = target_joint.tolist() + [target_gripper]
        elif robot_type == "Franka":
            target_xyz = action_i[:3] + state_np[:3]
            taget_rot = (Rotation.from_rotvec(action_i[3:6]) * Rotation.from_rotvec(state_np[3:6])).as_rotvec()
            target_quat = Rotation.from_rotvec(taget_rot).as_quat()
            target_gripper = action_i[6].item()
            if raw_embodiment_stats is not None:
                target_gripper = target_gripper / 0.1 * (left_gripper_max - left_gripper_min + eps) + left_gripper_min

            list_i = target_xyz.tolist() + target_quat.tolist() + [target_gripper]
        elif robot_type == "aloha":
            target_left_xyz = action_i[:3] + state_np[:3]
            target_left_rot = (Rotation.from_rotvec(action_i[3:6]) * Rotation.from_rotvec(state_np[3:6])).as_rotvec()
            target_left_euler = Rotation.from_rotvec(target_left_rot).as_quat()
            target_left_gripper = action_i[6].item()
            if raw_embodiment_stats is not None:
                target_left_gripper = (
                    target_left_gripper / 0.1 * (left_gripper_max - left_gripper_min + eps) + left_gripper_min
                )

            target_right_xyz = action_i[7:10] + state_np[7:10]
            target_right_rot = (
                Rotation.from_rotvec(action_i[10:13]) * Rotation.from_rotvec(state_np[10:13])
            ).as_rotvec()
            target_right_euler = Rotation.from_rotvec(target_right_rot).as_quat()
            target_right_gripper = action_i[13].item()
            if raw_embodiment_stats is not None:
                target_right_gripper = (
                    target_right_gripper / 0.1 * (right_gripper_max - right_gripper_min + eps) + right_gripper_min
                )

            list_i = (
                target_left_xyz.tolist()
                + target_left_euler.tolist()
                + [target_left_gripper]
                + target_right_xyz.tolist()
                + target_right_euler.tolist()
                + [target_right_gripper]
            )
            assert len(list_i) == 16
        else:
            raise ValueError(f"Unsupported robot type: {robot_type}")

        result_list.append(list_i)

    return result_list


def _prepare_batch(item_tmp, task_name, img_save_path, save_idx):
    robot_type = TASK_INFO[task_name]["robot_type"]
    item = {}

    item["prompt"] = TASK_INFO[task_name]["task"]
    item["observation/state"] = np.array(item_tmp["action"])

    img_keys = [
        "observation/image/high",
        "observation/image/left_hand",
        "observation/image/right_hand",
    ]

    for key in img_keys:
        if TASK_INFO[task_name][key] not in item_tmp["images"]:
            if robot_type == "UR5" and key == "observation/image/right_hand":
                item[key] = torch.zeros_like(item["observation/image/high"])
                continue
        img_byte = item_tmp["images"][TASK_INFO[task_name][key]]
        item[key] = np.array(Image.open(io.BytesIO(img_byte)))
        if img_save_path is not None:
            save_name = f"{key.replace('/', '_').replace('.', '_')}_{save_idx}.png"
            Image.fromarray(item[key]).save(img_save_path / save_name)

    item["batch_source"] = "rb"
    item["robot_type"] = [robot_type]
    if "action_groundtruth" in item_tmp:
        item["action_groundtruth"] = item_tmp["action_groundtruth"]

    return item


class Pi0Executor:
    def __init__(self, cfg):
        task_name = cfg.single_task
        run_id = cfg.robochallenge_job_id
        used_chunk_size = cfg.used_chunk_size
        if task_name in TASKS_USE_LESS_CHUNK_SIZE:
            used_chunk_size = 40
            logger.info("Task %s uses smaller chunk size: %s", task_name, used_chunk_size)
            
        self.task_name = task_name
        self.run_id = run_id
        self.used_chunk_size = used_chunk_size

        # # 加载模型并warm up
        # import time
        # t0 = time.time()
        # config = _config.get_config("pi0_robochallenge")
        # print("get_config cost", time.time() - t0); t0 = time.time()

        # self.policy = policy_config.create_trained_policy(config, ckpt_path, pytorch_device="cuda")
        # print("create_trained_policy cost", time.time() - t0); t0 = time.time()

        # self._warm_up_model()
        # print("warm_up cost", time.time() - t0)
        self.policy = WebsocketClientPolicy(host="127.0.0.1", port=cfg.policy_port)


        self.out_base_path = Path(f"output/{self.task_name}/{self.run_id}")
        os.makedirs(self.out_base_path, exist_ok=True)
        self.execution_idx = 0
        self.img_save_path: Optional[Path] = None
        self.pkl_save_path: Optional[Path] = None
        self.save_idx = 0

    def _warm_up_model(self):
        example = \
            {
                "observation/state": np.random.rand(7),
                "observation/image/high": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
                "observation/image/left_hand": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
                "observation/image/right_hand": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
                "prompt": "do something",
            }
        with (
            torch.inference_mode(),
        ):
            action_chunk = self.policy.infer(example)["actions"]
        logging.info(f"Warm up inference completed. Action shape: {action_chunk.shape}")

    def _start_new_execution(self, job_id):
        while any(self.out_base_path.glob(f"execution{self.execution_idx}_*")):
            self.execution_idx += 1
        execution_path = self.out_base_path / f"execution{self.execution_idx}_{job_id}"
        os.makedirs(execution_path, exist_ok=True)
        self.img_save_path = execution_path / "images"
        self.pkl_save_path = execution_path / "data"
        os.makedirs(self.img_save_path, exist_ok=True)
        os.makedirs(self.pkl_save_path, exist_ok=True)
        self.save_idx = 0
        logger.info("Start new execution: idx=%s path=%s", self.execution_idx, execution_path)
        self.execution_idx += 1

    def infer(self, item_tmp, new_execution=False):
        if new_execution or self.img_save_path is None:
            job_id = item_tmp.get("job_id", "default_job")
            self._start_new_execution(job_id)

        item = _prepare_batch(
            item_tmp,
            self.task_name,
            self.img_save_path,
            self.save_idx,
        )

        out = self.policy.infer(item)
        action_list = out["actions"][:self.used_chunk_size].tolist()

        item_tmp["our_infer_action"] = action_list
        with open(self.pkl_save_path / f"data_{self.save_idx}.pkl", "wb") as f:
            pickle.dump(item_tmp, f)
        self.save_idx += 1

        return action_list

