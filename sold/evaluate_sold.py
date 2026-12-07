import gym
import hydra
import json
from omegaconf import DictConfig
import os
from sold.train_sold import SOLDModule
from sold.utils.episode_runner import success_fraction
from sold.utils.training import resolve_device, set_seed
import torch
from torchvision import transforms
from torchvision.io import write_video
from tqdm import tqdm


def render_high_res(env: gym.Env) -> torch.Tensor:
    """The current frame as a float tensor of shape (3, 1024, 1024) in [0, 1]."""
    return transforms.ToTensor()(env.render(size=(1024, 1024)).copy())


def get_checkpoint_files(checkpoint_path: str) -> list[str]:
    if not os.path.isabs(checkpoint_path):
        checkpoint_path = os.path.join(hydra.utils.get_original_cwd(), checkpoint_path)

    if os.path.isfile(checkpoint_path):
        return [checkpoint_path] if checkpoint_path.endswith(".ckpt") else []
    elif os.path.isdir(checkpoint_path):
        return [os.path.join(checkpoint_path, file) for file in os.listdir(checkpoint_path) if file.endswith(".ckpt")]
    else:
        raise ValueError(f"The path '{checkpoint_path}' is neither a valid file nor directory.")


@hydra.main(config_path="../configs", config_name="evaluate_sold", version_base=None)
def evaluate(cfg: DictConfig):
    set_seed(cfg.seed)
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    checkpoint_files = get_checkpoint_files(cfg.checkpoint_path)
    device = resolve_device(cfg.device)

    for checkpoint in tqdm(checkpoint_files, disable=len(checkpoint_files) == 1, desc="Evaluating checkpoints"):
        env = hydra.utils.instantiate(cfg.env)
        sold = SOLDModule.load(checkpoint, env=env, map_location=device).to(device)

        # Log behavior videos.
        videos_dir = os.path.join(output_dir, "videos")
        os.makedirs(videos_dir, exist_ok=True)
        metrics_filename = os.path.join(output_dir, "metrics.jsonl")
        episode_returns, last_step_successes, mean_successes = [], [], []
        for episode_index in range(cfg.eval_episodes):
            checkpoint_filename = os.path.splitext(os.path.basename(checkpoint))[0]
            checkpoint_videos_dir = os.path.join(videos_dir, checkpoint_filename)
            os.makedirs(checkpoint_videos_dir, exist_ok=True)
            episode = sold.runner.play_episode(mode="eval", render=render_high_res)
            write_video(
                os.path.join(checkpoint_videos_dir, f"episode_obs_{episode_index}.mp4"),
                (torch.stack(episode["obs"]).permute(0, 2, 3, 1)),
                fps=10,
            )
            write_video(
                os.path.join(checkpoint_videos_dir, f"episode_high_res_{episode_index}.mp4"),
                (torch.stack(episode["rendered"]).permute(0, 2, 3, 1) * 255).to(torch.uint8),
                fps=10,
            )
            episode_returns.append(sum(episode["reward"]))
            if "success" in episode:  # Success at the episode's last step.
                last_step_successes.append(episode["success"])
            if "success_sum" in episode:  # Success over all its steps.
                mean_successes.append(success_fraction(episode))

        # Log return and success metrics.
        with open(metrics_filename, mode="a") as file:
            record = {
                "step": sold.num_steps,
                "checkpoint": checkpoint,
                "episode_returns": episode_returns,
            }
            if last_step_successes:
                record["last_step_success"] = sum(last_step_successes) / len(last_step_successes)
            if mean_successes:
                record["mean_success"] = sum(mean_successes) / len(mean_successes)
                record["episode_mean_successes"] = mean_successes
            record |= {f"timing/{name}_ms": milliseconds for name, milliseconds in sold.timings.summary().items()}
            file.write(json.dumps(record) + "\n")
        env.close()  # Each checkpoint has its own environment.


if __name__ == "__main__":
    os.environ["HYDRA_FULL_ERROR"] = "1"
    evaluate()
