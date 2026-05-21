import json
import logging
import os
import pickle
from contextlib import nullcontext
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torchvision.utils import save_image

# from model.modeling_spirit_vla import SpiritVLAPolicy
from .task_info import TASKS_USE_LESS_CHUNK_SIZE
import io
from PIL import Image

import msgpack_numpy 

import websockets.sync.client

import time


logger = logging.getLogger(__name__)


TASK_INFO = {
    "put_cup_on_coaster": {
        "task": "place the cup on the coaster",
        "rot_type": "euler",
        "robot_type": "ARX5",
        "action_type": "leftpos",
        "exterior_image_0_left": "right_hand",  # global
        "exterior_image_1_left": "high",  # right
        "wrist_image_left": "left_hand",  # arm
        "dataset_names": "robochallenge/arx5",
    },
    "arrange_paper_cups": {
        "task": "stack the four paper cups on top of the paper cup closest to the shelf one by one and place the stacked cups on the shelf",
        "rot_type": "euler",
        "robot_type": "ARX5",
        "action_type": "leftpos",
        "exterior_image_0_left": "right_hand",  # global
        "exterior_image_1_left": "high",  # right
        "wrist_image_left": "left_hand",  # arm
        "dataset_names": "robochallenge/arx5",
    }
}


class WebsocketClientPolicy:
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(self, host: str = "0.0.0.0", port: Optional[int] = None, api_key: Optional[str] = None) -> None:
        if host.startswith("ws"):
            self._uri = host
        else:
            self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self):
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri, compression=None, max_size=None, additional_headers=headers,
                    ping_interval=20,
                    ping_timeout=3000,
                    close_timeout=3000
                )
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                logging.info("Still waiting for server...")
                time.sleep(5)

    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        data = self._packer.pack(obs)
        self._ws.send(data)
        response = self._ws.recv()
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    def reset(self) -> None:
        pass


def _prepare_batch(item_tmp, task_name, img_save_path, save_idx):
    robot_type = TASK_INFO[task_name]["robot_type"]
    item = {}

    item["prompt"] = TASK_INFO[task_name]["task"]
    # item["state"] = np.array(item_tmp["action"])
    item["state"] = np.asarray(item_tmp["action"], dtype=np.float32)

    img_keys = [
        "exterior_image_0_left",
        "exterior_image_1_left",
        "wrist_image_left"
    ]

    for key in img_keys:
        img_byte = item_tmp["images"][TASK_INFO[task_name][key]]
        item[key] = np.array(Image.open(io.BytesIO(img_byte)))
        if img_save_path is not None:
            save_name = f"{key.replace('/', '_').replace('.', '_')}_{save_idx}.png"
            Image.fromarray(item[key]).save(img_save_path / save_name)

    item["batch_source"] = "rb"
    item["robot_type"] = [robot_type]
    if "action_groundtruth" in item_tmp:
        item["action_groundtruth"] = item_tmp["action_groundtruth"]
    
    item["dataset_names"] = TASK_INFO[task_name]["dataset_names"]
    item["endpoint"] = "infer"

    return item


class DreamzeroExecutor:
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

        self.policy = WebsocketClientPolicy(host="127.0.0.1", port=cfg.policy_port)

        self.out_base_path = Path(f"output/{self.task_name}/{self.run_id}")
        os.makedirs(self.out_base_path, exist_ok=True)
        self.execution_idx = 0
        self.img_save_path: Optional[Path] = None
        self.pkl_save_path: Optional[Path] = None
        self.save_idx = 0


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
        from openpi_client.msgpack_numpy import unpack_array
        action_list = unpack_array(out).tolist()

        item_tmp["our_infer_action"] = action_list
        with open(self.pkl_save_path / f"data_{self.save_idx}.pkl", "wb") as f:
            pickle.dump(item_tmp, f)
        self.save_idx += 1

        return action_list

