import argparse
import logging

from robot.interface_client import InterfaceClient
from robot.job_worker import job_loop
import time

import sys
from runner.wallx_executor import WallxExecutor
from runner.task_info import TASK_INFO

logger = logging.getLogger(__name__)
logging.basicConfig(
    filename='mylogfile.log',  # Log file name
    level=logging.INFO,  # Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    format='%(asctime)s %(levelname)s:%(message)s'  # Log format
)

DEFAULT_USER_ID = "test_user"
DEFAULT_JOBS = ["test_job"]
DEFAULT_ROBOT_ID = "test_robot"

def process_job(client, gpu_client, job_id, robot_id, image_size, image_type, action_type, duration, max_wait=600):
    try:
        start_time = time.time()
        while True:
            client.start_motion()
            logging.info("Started robot")
            state = client.get_state(image_size, image_type, action_type)
            if not state:
                time.sleep(0.5)
                continue
            if state['state'] == "size_none":
                client.post_size()
                time.sleep(0.5)
                continue
            if state['state'] != "normal" or state['pending_actions'] != 0:
                time.sleep(0.5)
                continue
            logging.info("get_robot_state time: %.2f", time.time() - state['timestamp'])

            # NOTE: 手动添加job_id
            if "job_id" not in state:
                state["job_id"] = job_id

            result = gpu_client.infer(state)
            logging.info(f"Inference result: { result}")
            # If you are unsure about the structure of the action (for example, its shape), you can refer to the `action` field of the `get_status` response.
            # For more information, please refer to the README.md file https://github.com/RoboChallenge/RoboChallengeInference?tab=readme-ov-file#robot-specific-notes.
            client.post_actions(result, duration, action_type)
            if time.time() - start_time > max_wait:
                logging.warning(f"Job {job_id} exceeded max wait time.")
                break
        client.end_motion()
    except Exception as e:
        logging.error(f"Error processing job {job_id}: {e}")
    finally:
        client.end_motion()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single_task", type=str, required=True)
    parser.add_argument("--robochallenge_job_id", type=str, required=True)
    parser.add_argument("--used_chunk_size", type=int, default=16)
    parser.add_argument("--policy_port", type=int, default=8000)
    
    cfg = parser.parse_args()
    
    # image_size = [224, 224]
    image_size = [640, 480] # NOTE: 重要！训练时输入是640, 480，resize with pad.
    image_type = ["high", "left_hand", "right_hand"] if TASK_INFO[cfg.single_task]["robot_type"] != "UR5" else ["left_hand", "right_hand"]
    action_type = TASK_INFO[cfg.single_task]["action_type"]
    duration = 1 / 30

    logger.info(f"image_size: {image_size}, image_type: {image_type}, action_type: {action_type}, duration: {duration}")

    user_token = "d5a60ae90867641e95f2b594c4bfb978"
    client = InterfaceClient(user_token)
    executor = WallxExecutor(cfg)
    logger.info(
        "Task name=%s run_id=%s checkpoint loaded.",
        cfg.single_task,
        cfg.robochallenge_job_id,
    )
    logger.info("Waiting RC to prepare the task and send observation...")

    # main job loop. This function monitors when jobs are ready to eval and do the evaluation
    job_loop(client, executor, cfg.robochallenge_job_id, image_size, image_type, action_type, duration)
    logging.info("All jobs processed.")


if __name__ == "__main__":
    main()
