from collections import defaultdict
from collections.abc import Mapping
import copy
from dataclasses import asdict, dataclass
import gym
import hydra
import numpy as np
from omegaconf import DictConfig
import os
from sold import rl
from sold.data.info import Fields
from sold.envs.vector import VectorEnv
from sold.modeling.autoencoder.base import Autoencoder
from sold.modeling.autoencoder.losses import reconstruction_loss
from sold.modeling.distributions import Moments
from sold.utils.episode_runner import DEFAULT_SUCCESS_LAST_N
from sold.utils.module import FreezeParameters
from sold.utils.training import OnlineModule, print_summary, set_seed
from sold.utils.visualizations import dynamics_figure, imagination_figures, reward_figures
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import Optimizer
from typing import Any
import warnings


@dataclass(frozen=True)
class OptimizerSettings:
    """Adam learning rate and gradient-norm clip of one model.

    warmup raises the learning rate linearly from 0 over the first warmup_updates gradient updates of every fit, in a
    fresh run as well as after resuming from a checkpoint (e.g. for an optimizer whose state the checkpoint lacks).
    """

    learning_rate: float
    grad_clip: float
    warmup_updates: int = 0
    warmup: bool = False

    def __post_init__(self) -> None:
        if self.warmup_updates < 0 or (self.warmup and self.warmup_updates == 0):
            raise ValueError(f"warmup_updates must be positive with warmup, and not negative: {self.warmup_updates}.")


OPTIMIZED_MODELS = ("dynamics", "reward", "actor", "critic", "autoencoder")


def optimization_settings(
    optimization: Mapping[str, Mapping[str, float]] | None, legacy_hparams: dict[str, Any]
) -> dict[str, dict[str, float]]:
    """The {learning_rate, grad_clip, warmup_updates, warmup} settings of each model in OPTIMIZED_MODELS.

    Old checkpoints store them as flat <model>_learning_rate and <model>_grad_clip hyperparameters, which are moved
    from legacy_hparams into the result (explicit optimization settings win).
    """
    grouped = {model: dict(settings) for model, settings in (optimization or {}).items()}
    for key in list(legacy_hparams):
        model, _, setting = key.partition("_")
        if model not in OPTIMIZED_MODELS:
            raise TypeError(f"Unexpected argument: {key}.")
        grouped.setdefault(model, {}).setdefault(setting, legacy_hparams.pop(key))
    return {model: asdict(OptimizerSettings(**grouped[model])) for model in OPTIMIZED_MODELS}


@dataclass
class Imagination:
    """Outputs of SOLDModule.imagine_ahead for horizon imagined steps."""

    lambda_returns: torch.Tensor  # (batch_size, horizon)
    predicted_values_targ: torch.Tensor  # Target critic's values, (batch_size, horizon).
    action_log_probs: torch.Tensor  # (batch_size, horizon)
    action_entropies: torch.Tensor  # (batch_size, horizon, 1)
    imagined_slots: torch.Tensor  # Context and imagined slots (detached), (batch_size, num_context + horizon, ...)
    num_context: int
    predicted_rewards: torch.Tensor  # (batch_size, horizon)
    instruction: torch.Tensor | None = None  # The static instruction of each imagined sequence, with language.


class SOLDModule(OnlineModule):
    GRADIENT_NORMS = ("reward_predictor", "actor", "critic")
    # The training stages, then the action selection's.
    STAGES = (
        *("autoencoder", "dynamics_loss", "reward_loss", "imagination", "actor_loss", "critic_loss"),
        *("encode", "act"),
    )

    def __init__(
        self,
        autoencoder: Autoencoder,
        dynamics_predictor,
        actor,
        critic,
        reward_predictor,
        finetune_autoencoder: bool,
        num_context: int | tuple[int, int],
        imagination_horizon: int,
        start_imagination_from_every: bool,
        actor_entropy_loss_weight: float,
        actor_gradients: str,
        return_lambda: float,
        discount_factor: float,
        critic_ema_decay: float,
        env: gym.Env,
        max_steps: int,
        num_seed: int,
        update_freq: int,
        num_updates: int,
        eval_freq: int,
        num_eval_episodes: int,
        batch_size: int,
        buffer_capacity: int,
        save_replay_buffer: bool,
        critic_regularization_weight: float = 0.1,
        profile: bool = True,
        keep_last_checkpoint_only: bool = False,
        async_updates: bool = True,
        success_last_n: int = DEFAULT_SUCCESS_LAST_N,
        optimization: Mapping[str, Mapping[str, float]] | None = None,  # Or flat legacy_hparams (old checkpoints).
        language: Mapping[str, Any] | None = None,
        **legacy_hparams: Any,
    ) -> None:
        """language: the settings with which the reward predictor, actor and critic read a static instruction
        (modeling.sold.prediction.Predictor), for environments with instructions (sold.envs.wrappers.instruction)."""
        optimization = optimization_settings(optimization, legacy_hparams)
        language = None if language is None else dict(language)
        # Every constructor argument but env, as Lightning's save_hyperparameters stored them in checkpoints.
        hparams = {
            name: value
            for name, value in locals().items()
            if name not in ("self", "env", "legacy_hparams", "__class__")
            and not (name == "language" and value is None)  # Text-off checkpoints keep their hyperparameters.
        }
        self.min_num_context, self.max_num_context = (
            (num_context, num_context) if isinstance(num_context, int) else num_context
        )
        if self.min_num_context > self.max_num_context:
            raise ValueError("min_num_context must be less than or equal to max_num_context.")
        sequence_length = imagination_horizon + self.max_num_context

        super().__init__(
            env,
            max_steps,
            num_seed,
            update_freq,
            num_updates,
            eval_freq,
            num_eval_episodes,
            batch_size,
            sequence_length,
            buffer_capacity,
            save_replay_buffer,
            profile,
            keep_last_checkpoint_only,
            async_updates,
            success_last_n,
        )
        self.hparams = hparams

        self.max_episode_steps = env.max_episode_steps  # Length of the slot history in select_action.
        self._steps: torch.Tensor | None = None  # select_action's step of each environment's episode (on the CPU).
        regression_infos = {
            "max_episode_steps": env.max_episode_steps,
            "num_slots": autoencoder.num_slots,
            "slot_dim": autoencoder.slot_dim,
        }
        self.autoencoder = autoencoder
        # Checked here (when both state a size): otherwise the first encoding fails with a shape error.
        image_size = getattr(getattr(autoencoder, "decoder", None), "image_size", None)
        frame_shape = getattr(getattr(env, "observation_space", None), "shape", None)
        if image_size is not None and frame_shape is not None and len(frame_shape) == 3:
            if tuple(image_size) != tuple(frame_shape[1:]):
                raise ValueError(
                    f"The autoencoder was trained on images of size {tuple(image_size)}, but the environment's frames "
                    f"are {tuple(frame_shape[1:])}: use the environment config (image_size) it was trained with, e.g. "
                    "environment@env=... for evaluate_sold.py, or train it on frames of this image_size."
                )
        if not finetune_autoencoder:  # Its weights are never updated, so they collect no gradients.
            self.autoencoder.requires_grad_(False)
        self.language = language
        head_infos = regression_infos | ({} if language is None else {"language": language})
        self.actor = actor(
            **head_infos,
            output_dim=env.action_space.shape[0],
            lower_bound=env.action_space.low,
            upper_bound=env.action_space.high,
        )
        self.critic = critic(**head_infos)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_target.requires_grad_(False)  # Updated only by EMA, never by gradients.
        self.reward_predictor = reward_predictor(**head_infos)
        self.dynamics_predictor = dynamics_predictor(
            num_slots=autoencoder.num_slots,
            slot_dim=autoencoder.slot_dim,
            sequence_length=imagination_horizon,
            action_dim=env.action_space.shape[0],
            input_buffer_size=sequence_length,
        )

        self.optimizer_settings = {model: OptimizerSettings(**settings) for model, settings in optimization.items()}
        self.actor_entropy_loss_weight = actor_entropy_loss_weight
        self.actor_gradients = actor_gradients
        self.finetune_autoencoder = finetune_autoencoder
        self.imagination_horizon = imagination_horizon
        self.start_imagination_from_every = start_imagination_from_every
        self.return_lambda = return_lambda
        self.discount_factor = discount_factor
        self.critic_ema_decay = critic_ema_decay
        self.critic_regularization_weight = critic_regularization_weight

        self.return_moments = Moments()
        self.register_buffer("discounts", torch.full((1, self.imagination_horizon), self.discount_factor))
        self.discounts = torch.cumprod(self.discounts, dim=1) / self.discount_factor

        self.current_losses = defaultdict(list)

    def configure_optimizers(self) -> list[Optimizer]:
        optimizers = [
            self._adam("dynamics", self.dynamics_predictor),
            self._adam("reward", self.reward_predictor),
            self._adam("actor", self.actor),
            self._adam("critic", self.critic),
        ]
        if self.finetune_autoencoder:  # Returned here so that its state is saved in checkpoints.
            optimizers.append(self._adam("autoencoder", self.autoencoder))
        return optimizers

    def training_step(self, batch: dict[str, torch.Tensor], visualize: bool = False) -> dict[str, Any]:
        dynamics_optimizer, reward_optimizer, actor_optimizer, critic_optimizer, *autoencoder_optimizers = (
            self.optimizers
        )
        images, actions, rewards = batch["obs"] / 255.0, batch["action"], batch["reward"]
        self._check_language(batch.get("instruction"), "The replay buffer")
        # The static instruction of each sequence: the same at every step.
        instruction = batch["instruction"][:, 0] if "instruction" in batch else None

        # Without fine-tuning, the autoencoder forward pass needs no autograd graph.
        with self.measure_gpu("learn/autoencoder"), torch.set_grad_enabled(self.finetune_autoencoder):
            reconstruction = self._autoencoder_stage(images, actions)
        if self.finetune_autoencoder:
            self._optimize("autoencoder", autoencoder_optimizers[0], reconstruction["reconstruction_loss"])

        # Detach slots to prevent gradients from flowing back to the autoencoder model.
        slots = reconstruction["slots"].detach()
        outputs = dict(reconstruction)

        # Learn to predict dynamics in slot-space.
        with self.measure_gpu("learn/dynamics_loss"):
            outputs |= self.compute_dynamics_loss(images, slots, actions)
        self._optimize("dynamics", dynamics_optimizer, outputs["dynamics_loss"])

        # Learn to predict rewards from the slot representation.
        with self.measure_gpu("learn/reward_loss"):
            outputs |= self.compute_reward_loss(images, outputs["reconstructions"], slots, rewards, instruction)
        self._optimize("reward", reward_optimizer, outputs["reward_loss"])

        # Update the target critic network.
        with self.measure_gpu("learn/critic_target"):
            rl.returns.ema_update(self.critic_target, self.critic, self.critic_ema_decay)

        # Perform latent imagination to train the actor and critic.
        with self.measure_gpu("learn/imagination"):
            imagination = self.imagine_ahead(slots, actions, instruction)

        # Learn the actor.
        with self.measure_gpu("learn/actor_loss"):
            outputs |= self.compute_actor_loss(
                imagination.lambda_returns,
                imagination.predicted_values_targ,
                imagination.action_log_probs,
                imagination.action_entropies,
            )
        self._optimize("actor", actor_optimizer, outputs["actor_loss"])

        # Learn the critic.
        with self.measure_gpu("learn/critic_loss"):
            outputs |= self.compute_critic_loss(
                imagination.imagined_slots,
                imagination.num_context,
                imagination.lambda_returns,
                imagination.predicted_values_targ,
                imagination.instruction,
            )
        self._optimize("critic", critic_optimizer, outputs["critic_loss"])

        if visualize:
            with self.measure_gpu("learn/visualization"):
                self.log_visualizations(rewards, reconstruction, outputs, imagination, instruction)
        return outputs

    @staticmethod
    def _language_args(instruction: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
        """A stage's extra instruction argument, passed only with language: without it the stages run as before."""
        return () if instruction is None else (instruction,)

    def _check_language(self, instruction: torch.Tensor | None, source: str) -> None:
        """Instructions (their ids in the last dimension) must come with language, and only with it."""
        if instruction is not None and self.language is None:
            raise ValueError(f"{source} has instructions, but the model was built without language.")
        if instruction is None and self.language is not None:
            raise ValueError(f"{source} has no instructions, but the model was built with language.")
        if instruction is not None and instruction.dtype != torch.int64:
            raise ValueError(f"{source} has instructions of dtype {instruction.dtype}, not token ids (torch.int64).")
        if (
            instruction is not None
            and self.language is not None
            and instruction.shape[-1] != self.language["max_length"]
        ):
            raise ValueError(
                f"{source} has instructions of {instruction.shape[-1]} ids, but the model reads "
                f"max_length={self.language['max_length']}."
            )

    def restore(self, checkpoint: dict[str, Any]) -> None:
        """OnlineModule.restore, warning when the run's actor squashes its mean otherwise than the checkpoint's did
        (BUGS_AND_PITFALLS.md #28; checkpoints saved before squash_mean existed clamp it)."""
        saved_actor = checkpoint.get("hyper_parameters", {}).get("actor")
        if saved_actor is not None:
            saved = getattr(saved_actor, "keywords", {}).get("squash_mean", False)
            if saved != self.actor.squash_mean:
                warnings.warn(
                    f"The checkpoint's actor was trained with squash_mean={saved}, this run's has "
                    f"squash_mean={self.actor.squash_mean}: its actions change wherever the raw mean is past the "
                    "bounds (BUGS_AND_PITFALLS.md #28; set model.actor.squash_mean to keep the checkpoint's).",
                    stacklevel=2,
                )
        super().restore(checkpoint)

    def check_replay_buffer_fields(self, fields: Fields) -> None:
        field = fields.get("instruction")
        instruction = None if field is None else torch.empty(field.shape, dtype=field.dtype)
        self._check_language(instruction, "The saved replay buffer")

    @torch.no_grad()
    def log_visualizations(
        self,
        rewards: torch.Tensor,
        reconstruction: dict[str, Any],
        outputs: dict[str, Any],
        imagination: Imagination,
        instruction: torch.Tensor | None = None,
    ) -> None:
        """Log figures of the first sample of a training batch (after each evaluation).

        reconstruction: the autoencoder's outputs; outputs: those of compute_dynamics_loss and compute_reward_loss;
        instruction: the batch's static instructions, with language. Attention maps show the reward predictor and actor
        after this step's update.
        """
        first_instruction = None if instruction is None else instruction[:1]
        self.log_image(
            "autoencoder_reconstruction",
            self.autoencoder.visualize_reconstruction({k: v[0] for k, v in reconstruction.items() if v.dim() > 0}),
        )
        self.log_image(
            "dynamics_prediction",
            dynamics_figure(self.autoencoder, reconstruction, outputs["num_context"], outputs["predicted_outputs"]),
        )
        figures = reward_figures(
            self.reward_predictor, reconstruction, rewards, outputs["predicted_rewards"], first_instruction
        )
        figures |= imagination_figures(
            self.autoencoder,
            self.actor,
            imagination.imagined_slots,
            imagination.num_context,
            imagination.predicted_rewards,
            None if imagination.instruction is None else imagination.instruction[:1],
        )
        for name, image in figures.items():
            self.log_image(name, image)

    def _autoencoder_stage(self, images: torch.Tensor, actions: torch.Tensor) -> dict[str, Any]:
        return reconstruction_loss(self.autoencoder, images, actions)

    def _adam(self, model_name: str, model: torch.nn.Module) -> torch.optim.Adam:
        learning_rate = self.optimizer_settings[model_name].learning_rate
        return torch.optim.Adam(model.parameters(), lr=learning_rate, fused=self.fused_optimizers or None)

    def _optimize(self, model_name: str, optimizer, loss: torch.Tensor) -> None:
        """One gradient step on loss, clipping the gradient norm to the model's grad_clip."""
        with self.measure_gpu(f"learn/{model_name}_update"):
            optimizer.zero_grad()
            loss.backward()
            grad_clip = self.optimizer_settings[model_name].grad_clip
            if grad_clip > 0:
                clip_grad_norm_([param for group in optimizer.param_groups for param in group["params"]], grad_clip)
            self._warm_up(model_name, optimizer)
            optimizer.step()

    def _warm_up(self, model_name: str, optimizer) -> None:
        """Scale the learning rate during the model's warmup at the start of a run (see OptimizerSettings)."""
        settings = self.optimizer_settings[model_name]
        if not settings.warmup:
            return
        scale = min(1.0, (self.num_updates_this_run + 1) / settings.warmup_updates)
        self.learning_rates[model_name] = settings.learning_rate * scale
        for group in optimizer.param_groups:
            group["lr"] = self.learning_rates[model_name]

    def sample_num_context(self) -> int:
        return torch.randint(self.min_num_context, self.max_num_context + 1, (1,)).item()

    # Each training stage is a public method that switches module modes, freezes parameters and draws num_context,
    # around a _<stage>_stage method of tensors only, which compile_stages can replace by its compiled version.
    def compute_dynamics_loss(self, images: torch.Tensor, slots: torch.Tensor, actions: torch.Tensor) -> dict[str, Any]:
        self.dynamics_predictor.train()
        num_context = self.sample_num_context()
        return self._dynamics_loss_stage(images, slots, actions, num_context) | {"num_context": num_context}

    def _dynamics_loss_stage(
        self, images: torch.Tensor, slots: torch.Tensor, actions: torch.Tensor, num_context: int
    ) -> dict[str, Any]:
        future_slots = self.dynamics_predictor.predict_slots(
            slots, actions[:, 1:].clone().detach(), steps=self.imagination_horizon, num_context=num_context
        )
        future_outputs = self.autoencoder.decode(future_slots)
        slot_loss = F.mse_loss(future_slots, slots[:, num_context : num_context + self.imagination_horizon])
        image_loss = F.mse_loss(
            future_outputs["reconstructions"], images[:, num_context : num_context + self.imagination_horizon]
        )

        # For figures: the first sample's decoded predictions (the batch is freed after the update).
        predicted_outputs = {k: v[:1].detach().clone() for k, v in future_outputs.items()}
        return {
            "slot_loss": slot_loss,
            "image_loss": image_loss,
            "dynamics_loss": slot_loss + image_loss,
            "predicted_outputs": predicted_outputs,
        }

    def compute_reward_loss(
        self,
        images: torch.Tensor,
        reconstructions: torch.Tensor,
        slots: torch.Tensor,
        rewards: torch.Tensor,
        instruction: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        return self._reward_loss_stage(slots, rewards, *self._language_args(instruction))

    def _reward_loss_stage(
        self, slots: torch.Tensor, rewards: torch.Tensor, instruction: torch.Tensor | None = None
    ) -> dict[str, Any]:
        is_firsts = torch.isnan(rewards)  # We add NaN as a reward on the first time-step.
        predicted_rewards_dist = self.reward_predictor(slots.detach(), instruction=instruction)
        log_probs = predicted_rewards_dist.log_prob(torch.nan_to_num(rewards).unsqueeze(2))
        # Masked means: boolean indexing syncs with the GPU.
        valid = (~is_firsts).to(log_probs.dtype)
        num_valid = valid.sum()

        predicted_rewards = predicted_rewards_dist.mean.squeeze(2).detach()
        squared_errors = (predicted_rewards - torch.nan_to_num(rewards)) ** 2
        # A metric: detached, converted to a number only when logged (no GPU sync).
        return {
            "reward_loss": -(log_probs.reshape(valid.shape) * valid).sum() / num_valid,
            "predicted_rewards": predicted_rewards,
            "reward_mse_loss": (squared_errors * valid).sum() / num_valid,
        }

    def imagine_ahead(
        self, slots: torch.Tensor, actions: torch.Tensor, instruction: torch.Tensor | None = None
    ) -> Imagination:
        """instruction: each sequence's static instruction (batch_size, max_length), with language."""
        self.dynamics_predictor.eval()
        num_context = self.max_num_context if self.start_imagination_from_every else self.sample_num_context()
        if instruction is not None and self.start_imagination_from_every:  # One imagined sequence per start.
            instruction = instruction.repeat_interleave(slots.shape[1] - self.max_num_context + 1, dim=0)
        # Only the actor (and through the imagined slots the dynamics model) gets gradients.
        with FreezeParameters([self.reward_predictor, self.critic]):
            outputs = self._imagination_stage(slots, actions, num_context, *self._language_args(instruction))
        return Imagination(**outputs, num_context=num_context, instruction=instruction)

    def _imagination_stage(
        self, slots: torch.Tensor, actions: torch.Tensor, num_context: int, instruction: torch.Tensor | None = None
    ) -> dict[str, Any]:
        action_log_probs, action_entropies = [], []
        if self.start_imagination_from_every:
            slots_context = (
                slots.unfold(dimension=1, size=self.max_num_context, step=1).flatten(end_dim=1).permute(0, 3, 1, 2)
            )
            actions_context = (
                actions.unfold(dimension=1, size=self.max_num_context, step=1)
                .flatten(end_dim=1)
                .permute(0, 2, 1)[:, 1:]
            )
        else:
            slots_context = slots[:, :num_context].detach()
            actions_context = actions[:, 1:num_context].detach()

        for _ in range(self.imagination_horizon):
            action_dist = self.actor(slots_context.detach(), start=slots_context.shape[1] - 1, instruction=instruction)
            selected_action = action_dist.rsample().squeeze(1)
            actions_context = torch.cat([actions_context, selected_action.unsqueeze(1)], dim=1)
            action_log_probs.append(action_dist.log_prob(selected_action.unsqueeze(1)))
            action_entropies.append(action_dist.entropy())

            predicted_slots = self.dynamics_predictor.predict_slots(
                slots_context, actions_context, steps=1, num_context=slots_context.shape[1]
            )
            slots_context = torch.cat([slots_context, predicted_slots], dim=1)

        predicted_rewards = self.reward_predictor(slots_context, start=num_context, instruction=instruction)
        predicted_values = self.critic(slots_context, start=num_context, instruction=instruction)
        predicted_rewards, predicted_values = predicted_rewards.mean.squeeze(-1), predicted_values.mean.squeeze(-1)
        slots_context = slots_context.detach()
        values_targ = self.critic_target(slots_context[:, :-1], start=num_context - 1, instruction=instruction)
        return {
            "lambda_returns": self.compute_lambda_returns(predicted_rewards, predicted_values),
            "predicted_values_targ": values_targ.mean.squeeze(-1),
            "action_log_probs": torch.stack(action_log_probs, dim=1).squeeze(2),
            "action_entropies": torch.stack(action_entropies, dim=1),
            "imagined_slots": slots_context,
            "predicted_rewards": predicted_rewards.detach(),
        }

    def compute_actor_loss(
        self,
        lambda_returns: torch.Tensor,
        predicted_values_targ: torch.Tensor,
        action_log_probs: torch.Tensor,
        action_entropies: torch.Tensor,
    ) -> dict[str, Any]:
        return self._actor_loss_stage(lambda_returns, predicted_values_targ, action_log_probs, action_entropies)

    def _actor_loss_stage(
        self,
        lambda_returns: torch.Tensor,
        predicted_values_targ: torch.Tensor,
        action_log_probs: torch.Tensor,
        action_entropies: torch.Tensor,
    ) -> dict[str, Any]:
        offset, invscale = self.return_moments(lambda_returns[:, :-1])  # Updates the running return percentiles.
        return rl.losses.actor_loss(
            lambda_returns,
            predicted_values_targ,
            action_log_probs,
            action_entropies,
            self.discounts,
            offset,
            invscale,
            self.actor_gradients,
            self.actor_entropy_loss_weight,
        )

    def compute_critic_loss(
        self,
        imagined_slots: torch.Tensor,
        num_context: int,
        lambda_returns: torch.Tensor,
        predicted_values_targ: torch.Tensor,
        instruction: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        return self._critic_loss_stage(
            imagined_slots, num_context, lambda_returns, predicted_values_targ, *self._language_args(instruction)
        )

    def _critic_loss_stage(
        self,
        imagined_slots: torch.Tensor,
        num_context: int,
        lambda_returns: torch.Tensor,
        predicted_values_targ: torch.Tensor,
        instruction: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        return rl.losses.critic_loss(
            self.critic(imagined_slots[:, :-1], start=num_context - 1, instruction=instruction),
            lambda_returns,
            predicted_values_targ,
            self.discounts,
            self.critic_regularization_weight,
        )

    def compute_lambda_returns(self, rewards: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        return rl.returns.lambda_returns(rewards, values, self.discount_factor, self.return_lambda)

    def select_action(
        self,
        observation: torch.Tensor,
        is_first: bool | torch.Tensor = False,
        mode: str = "train",
        instruction: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """is_first: whether each environment's observation is the first of its episode, a bool for all of them or a
        (num_envs,) bool tensor: each environment's episode can start on its own step."""
        if mode not in ("train", "eval", "random"):
            raise ValueError(f"Invalid mode: {mode}")
        self._check_language(instruction, "The environment")
        observation = observation / 255.0  # (num_envs, 3, height, width)
        num_envs = observation.shape[0]
        is_first = torch.as_tensor(is_first, dtype=torch.bool).cpu()
        if is_first.dim() == 0:
            is_first = is_first.expand(num_envs)
        if is_first.shape != (num_envs,):
            raise ValueError(f"Expected is_first of shape () or ({num_envs},), got {tuple(is_first.shape)}.")

        # Encode the images into slots and add them to each episode's slot history, a buffer of max_episode_steps steps
        # (static shapes, so that the compiled stages replay one CUDA graph at every step). The steps count on the CPU.
        if is_first.all():
            self._slot_history = observation.new_zeros(
                num_envs, self.max_episode_steps, self.autoencoder.num_slots, self.autoencoder.slot_dim
            )
            self._steps = torch.zeros(num_envs, dtype=torch.int64)
        elif self._steps is None or self._steps.shape != (num_envs,):
            raise ValueError("The first step of every environment's first episode must be marked is_first.")
        elif is_first.any():  # Restarted environments forget their previous episode (masked, but NaNs would leak).
            self._slot_history[is_first.to(observation.device)] = 0
        self._steps[is_first] = 0
        if (self._steps >= self.max_episode_steps).any():
            raise ValueError(f"An episode lasted more than max_episode_steps={self.max_episode_steps} steps.")
        steps = self._steps.to(observation.device, copy=True)  # Not the counts themselves, on a CPU.
        rows = torch.arange(num_envs, device=observation.device)
        images, actions = observation.unsqueeze(1), self.last_action.unsqueeze(1)
        slots = None
        if not is_first.all():  # Continue the episodes from their last slots.
            if (self._steps == self._steps[0]).all():  # In lockstep: the slice earlier versions encoded from.
                last_slots = self._slot_history[:, int(self._steps[0]) - 1]
            else:  # Some environments restarted (their rows are replaced below) or run on their own steps.
                last_slots = self._slot_history[rows, (steps - 1).clamp(min=0)]
            slots = self._encode_stage(images, actions, last_slots)
        if is_first.any():  # Start the new episodes from the initial slots.
            initial_slots = self._encode_stage(images, actions, None)
            first = is_first.to(observation.device).view(num_envs, 1, 1, 1)
            slots = initial_slots if slots is None else torch.where(first, initial_slots, slots)
        self._slot_history[rows, steps] = slots[:, 0]
        self._steps += 1

        if mode == "random":
            selected_action = torch.stack(
                [torch.from_numpy(self.env.action_space.sample().astype(np.float32)) for _ in range(num_envs)]
            ).to(self.actor.lower_bound.device)
            return torch.clamp(selected_action, self.actor.lower_bound, self.actor.upper_bound)
        return self._act_stage(self._slot_history, steps, mode, *self._language_args(instruction)).clone()

    def _encode_stage(
        self, images: torch.Tensor, actions: torch.Tensor, prior_slots: torch.Tensor | None
    ) -> torch.Tensor:
        """One SAVi step: the slots (num_envs, 1, num_slots, slot_dim) of images (num_envs, 1, 3, height, width)."""
        return self.autoencoder.encode(images, actions, prior_slots=prior_slots)

    def _act_stage(
        self, slot_history: torch.Tensor, index: torch.Tensor, mode: str, instruction: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The actions (num_envs, action_dim) at each environment's time step index (num_envs,) of the slot history:
        sampled ("train") or the mode; instruction: the episodes' static instructions (num_envs, max_length), with
        language."""
        action_dist = self.actor(slot_history, index=index, instruction=instruction)
        selected_action = action_dist.sample() if mode == "train" else action_dist.mode
        selected_action = selected_action.reshape(slot_history.shape[0], -1)
        # Clamp every dimension to its own bounds (the actor keeps them as buffers on the module's device).
        return torch.clamp(selected_action, self.actor.lower_bound, self.actor.upper_bound).detach()


@hydra.main(config_path="../configs", config_name="train_sold", version_base=None)
def train(cfg: DictConfig):
    if cfg.logger.log_to_wandb:
        import wandb

        wandb.init(project="sold", name=cfg.experiment, config=dict(cfg), sync_tensorboard=True)
    print_summary(cfg)
    set_seed(cfg.seed)
    torch.set_float32_matmul_precision(cfg.float32_matmul_precision)
    if cfg.num_envs == 1:
        sold = hydra.utils.instantiate(cfg.model)
    else:  # Each environment in its own process, built from the environment config.
        env_factory = hydra.utils.instantiate(cfg.model.env, _partial_=True)
        sold = hydra.utils.instantiate(cfg.model, env=VectorEnv(env_factory, cfg.num_envs, cfg.seed))
    logger = hydra.utils.instantiate(cfg.logger.tensorboard)
    try:
        sold.fit(
            logger,
            device=cfg.device,
            checkpoint=os.path.abspath(cfg.checkpoint) if cfg.checkpoint else None,
            replay_buffer=os.path.abspath(cfg.replay_buffer) if cfg.replay_buffer else None,
            fused_optimizers=cfg.fused_optimizers,
            compile_mode=cfg.compile.mode,
            compile_stages=cfg.compile.stages,
            autocast_dtype=cfg.autocast.dtype,
            autocast_stages=cfg.autocast.stages,
        )
    finally:
        sold.env.close()

    if cfg.logger.log_to_wandb:
        wandb.finish()


if __name__ == "__main__":
    os.environ["HYDRA_FULL_ERROR"] = "1"
    train()
