import gym
import hydra
import json
from omegaconf import DictConfig
import os
from sold.train_sold import SOLDModule
from sold.utils.episode_runner import EpisodeSuccess, average_success_metrics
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
    if cfg.success_last_n is not None:
        EpisodeSuccess(cfg.success_last_n)  # Checks the window before any environment is built.

    for checkpoint in tqdm(checkpoint_files, disable=len(checkpoint_files) == 1, desc="Evaluating checkpoints"):
        env = hydra.utils.instantiate(cfg.env)
        sold = SOLDModule.load(checkpoint, env=env, map_location=device).to(device)

        # Log behavior videos.
        videos_dir = os.path.join(output_dir, "videos")
        os.makedirs(videos_dir, exist_ok=True)
        metrics_filename = os.path.join(output_dir, "metrics.jsonl")
        # The success window: the config's, or else the checkpoint's.
        success_last_n = sold.success_last_n if cfg.success_last_n is None else cfg.success_last_n
        episode_returns, episode_successes = [], []
        for episode_index in range(cfg.eval_episodes):
            checkpoint_filename = os.path.splitext(os.path.basename(checkpoint))[0]
            checkpoint_videos_dir = os.path.join(videos_dir, checkpoint_filename)
            os.makedirs(checkpoint_videos_dir, exist_ok=True)
            episode = sold.runner.play_episode(mode="eval", render=render_high_res, success_last_n=success_last_n)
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
            episode_successes.append(episode["success_metrics"])

        # Log return and success metrics.
        with open(metrics_filename, mode="a") as file:
            record = {
                "step": sold.num_steps,
                "checkpoint": checkpoint,
                "episode_returns": episode_returns,
                "success_last_n": success_last_n,
            }
            # Each success metric's mean over the episodes that have it, and for all but the last step's, their values.
            record |= average_success_metrics(episode_successes)
            for name in dict.fromkeys(name for metrics in episode_successes for name in metrics):
                if name != "last_step_success":
                    record[f"episode_{name}es"] = [metrics[name] for metrics in episode_successes if name in metrics]
            record |= {f"timing/{name}_ms": milliseconds for name, milliseconds in sold.timings.summary().items()}
            file.write(json.dumps(record) + "\n")
        env.close()  # Each checkpoint has its own environment.


if __name__ == "__main__":
    os.environ["HYDRA_FULL_ERROR"] = "1"
    evaluate()
