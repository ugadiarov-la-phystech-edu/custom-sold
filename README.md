# SOLD: Slot-Attention for Object-centric Latent Dynamics

**[AIS, University of Bonn](https://www.ais.uni-bonn.de/index.html)**

[Malte Mosbach](https://maltemosbach.github.io/)&ast;, [Jan Niklas Ewertz]()&ast;, [Angel Villar-Corrales](http://angelvillarcorrales.com/templates/home.php), [Sven Behnke](https://www.ais.uni-bonn.de/behnke/)

[[`Paper`](https://arxiv.org/abs/2410.08822)] &nbsp; [[`Website`](https://slot-latent-dynamics.github.io/)] &nbsp; [[`BibTeX`](https://slot-latent-dynamics.github.io/bibtex.txt)]

**Slot-Attention for Object-centric Latent Dynamics (SOLD)** is a model-based reinforcement learning algorithm operating on a structured latent representation in its world model.

![SOLD Overview](assets/sold_overview.png)


[//]: # (<img src="docs/sample_rollout.png" width="100%"><br/>)

## Installation
### Conda
SOLD runs on MuJoCo 4.1 through [fbc](https://github.com/ugadiarov-la-phystech-edu/fbc), the MuJoCo 4.1 port of
fetch-block-construction, and [multi-object-fetch-with-text](https://github.com/AntoninaKOR/multi-object-fetch-with-text),
branch `master_mujoco4`. No MuJoCo binaries, licence key or `LD_LIBRARY_PATH` settings are needed.
Clone both next to this repository and create the `mof-text4` conda environment (Python 3.11) with them:
```bash
git clone https://github.com/ugadiarov-la-phystech-edu/fbc.git ../fbc
git clone -b master_mujoco4 https://github.com/AntoninaKOR/multi-object-fetch-with-text.git ../multi-object-fetch-with-text
cd ../multi-object-fetch-with-text
sed -i '1s/.*/name: mof-text4/' environment.yml && ./create_conda_env.sh && git checkout environment.yml
cd -
```
Then add SOLD's pinned dependencies to the environment and install this repository's `sold` package (editable, so
changes apply directly):
```bash
./update_mof_text_env.sh            # -n NAME for another environment; --lfs-pull, --smoke-test (see its header)
```

fbc's physics mode is set by `FBC_PHYSICS` (default `native`: plain MuJoCo 4.1, the fastest). `standard` and `exact`
restore more of mujoco-py 2.1's behaviour, at 2-9x the cost per step (see fbc's README). The released checkpoints were
trained on mujoco-py 2.1.

`master_mujoco4` has no Multicolor or Stack environments, so the `*_multicolor*` and `stack_onto1*` presets do
not run with it. multi-object-fetch-with-text's `dev_mujoco4` branch ports them to MuJoCo 4.1 (without the Shaped and
LiftRamp Stack rewards, which only its mujoco-py 2.1 branch `stack-shaped-reward` has).

### Apptainer
Alternatively, we provide an [`Apptainer`](apptainer/multi_object_fetch.def) build file to simplify installation
(the same MuJoCo 4.1 stack; untested so far).
To build the `.sif` image, run:
```bash
cd apptainer && apptainer build sold.sif multi_object_fetch.def
```
To start a training run inside the container:
```bash
apptainer run --nv ../sold.sif python train_sold.py
```
> [!NOTE] 
>If you're on a SLURM cluster, you can submit training jobs using this container with the provided run script `sbatch slurm.sh train_sold.py`.



## Training
The training routine consists of two stages: [pre-training a SAVi model](#pre-training-a-savi-model) and 
[training a SOLD model](#training-a-sold-model) on top of it.

### Pre-training a SAVi model
The SAVi models (or autoencoders generally) are pre-trained on static datasets of random trajectories. 
Such datasets can be generated using the following script:
```bash
python generate_dataset.py experiment=my_dataset env.name=ReachRed_0to4Distractors_Dense-v1
```

To train a SAVi model, specify the dataset to be trained on and model parameters such as the number of slots in [`train_autoencoder.yaml`](./configs/train_autoencoder.yaml) and run:
```bash
python train_autoencoder.py experiment=my_savi_model
```

<details>
    <summary><i>Show sample pre-training results</i></summary>
    Good SAVi models should learn to split the scene into meaningful objects and keep slots assigned to the same object over time.
    Examples of SAVi models pre-trained for a reaching and picking task are shown below.
    <img src="assets/savi_reach_red.png" width="49%" align="top"> <img src="assets/savi_pick_red.png" width="49%" align="top">
</details>

### Training a SOLD model

To train SOLD, a checkpoint path to the pre-trained SAVi model is required, which can be specified in the [`train_sold.yaml`](./configs/train_sold.yaml) configuration file.
Then, to start the training, run:
```bash
python train_sold.py
```

Complete run setups for the PushRed and PickRed tasks are in [`configs/preset`](./configs/preset), e.g.:
```bash
python train_sold.py preset=pick_red_finetune
```
All results are stored in the [`experiments`](./experiments) directory.

By default, the training stages are compiled with `torch.compile` and replayed as CUDA graphs, which makes the updates
about three times faster on a GPU; the first update compiles for several minutes. To train without compiling (e.g. on a
CPU, or to debug), run:
```bash
python train_sold.py compile.mode=null
```
`compile.mode=default` compiles without CUDA graphs; `compile.stages` limits it to some stages (see `SOLDModule.STAGES`).
`autocast.dtype=bfloat16` runs the matmuls, convolutions and attention of the stages in `autocast.stages` in bfloat16
(all but SAVi's encoding by default); distributions, losses, returns, parameters and optimizer states stay float32.
It is on by default; `autocast.dtype=null` trains in float32.

A checkpoint is written after every evaluation (`model.eval_freq` steps) and replaces the run's earlier ones;
`model.keep_last_checkpoint_only=False` keeps them all. A run resumes from one of its checkpoints with `checkpoint=PATH`.
Checkpoints record only the replay buffer's bookkeeping
(also kept in the buffer directory as `bookkeeping.pt`), so the resumed run continues with the old run's buffer as long as
that run's `logs/version_N/replay_buffer` directory still exists; `model.save_replay_buffer=True` also copies the buffer's
files (about 15 GB of 64x64 frames, 61 GB of 128x128 ones) next to each checkpoint, for runs whose log directory may be
deleted. Checkpoints of older runs do not point to their buffer: rebuild its `bookkeeping.pt` with
`scripts/rebuild_replay_buffer_bookkeeping.py` and pass the directory as `replay_buffer=DIR`.
A resumed run rebuilds its models from the current config, so settings added since it started apply to it: e.g.
`model.actor.squash_mean` (`BUGS_AND_PITFALLS.md` #28; resuming warns when it differs from the checkpoint's), which
`model.actor.squash_mean=False` turns off.

`model.optimization.autoencoder.warmup=True` raises SAVi's learning rate linearly from 0 over the first 300 updates
(`warmup_updates`) of a run with `model.finetune_autoencoder=True`, fresh or resumed; it is off by default. The other
models have the same switch, with `warmup_updates` 0, so turning it on for them needs `warmup_updates` too.

By default 8 environments are stepped in parallel, each in its own process, with batched action selection;
`num_envs=1` steps a single environment in the main process:
```bash
python train_sold.py preset=push_red num_envs=1
```
The number of updates per environment step stays the same, so runs remain comparable. Each environment ends its episodes
on its own (e.g. when a multi_object_fetch simulation becomes unstable) and starts a new one at once; step
counts count only the environments stepped, and the episode statistics (`train/episode_return`, the success metrics
below, ...) are logged once N episodes have ended. When an evaluation is due (every `eval_freq` env steps), the
environments finish their episodes first, waiting for each other, so that the evaluation and its checkpoint come with
no episode in progress: with N environments, up to about `N * max_episode_steps` env steps later (a warning tells when
that skips an evaluation). Evaluation plays rounds of N episodes, each environment starting its next one as soon as its
last ends.
Episodes too short for one training sequence (`model.imagination_horizon` plus the largest `model.num_context`
observations) are not stored in the replay buffer (`train/skipped_episodes` counts them), but their returns and success
are logged. The training episodes' statistics include those of the random seed steps (`model.num_seed`).

By default (`model.async_updates=True`) the models are updated while the environments step: the actions are sent to the
environment processes, the updates run, and only then are the results gathered, so the GPU no longer waits for the
environments nor they for it. The updates per environment step are those of the synchronous rounds (`num_updates` per
`update_freq` steps, the remainder carried): the updates earned by a step run while the environments take the next one,
so they sample a replay buffer without the step in flight. The updates still owed run before an evaluation (so that
checkpoints hold every update their steps earned) and at the end of training, and the metrics are logged once per
`update_freq` steps as before (`train/updates_this_run` counts the updates). The collection is then timed as
`timing/collect/env_send_ms` and `timing/collect/env_wait_ms`, the time still spent waiting for the environments after
the updates, instead of `timing/collect/env_step_ms`. It helps when an update takes about as long as an environment
step or longer; with `num_envs=1` the environment steps in the main process and nothing overlaps.
`model.async_updates=False` restores the synchronous rounds: collect `update_freq` steps, then run their updates.


<details>
    <summary><i>Show sample training outputs</i></summary>
    When training a SOLD model, you can check different visualisations to monitor the training progress. 
    The <i>dynamics_prediction</i> plot highlights the differences between the ground truth and the predicted future states, and 
    shows the forward prediction of each slot.
    <p align="center">
      <img src="assets/dynamics_reach_red.png" width="100%">
    </p>
    In addition, visualisations of <i>actor_attention</i> or <i>reward_predictor_attention</i>, as shown below, can be used to 
    understand what the model is paying attention to when predicting the current reward, i.e. which elements of the scene 
    the model considers to be reward-predictive.
    <p align="center">
      <img src="assets/reward_predictor_attention_reach_red.png" width="100%">
    </p>
</details>



For further evaluation of a trained model or a set of models in a directory, you can run:
```bash
python evaluate_sold.py checkpoint_path=PATH_TO_CHECKPOINT(S)
```
which will log performance metrics and visualizations for the given checkpoints.

#### Success metrics
Where the environment reports `info["success"]` (multi_object_fetch, Language-Table), training and evaluation episodes
are logged with four success metrics (`train/*` and `eval/*`), each the mean over the episodes that have it:
- `last_step_success`: success at the episode's last step;
- `mean_success`: the fraction of its simulator steps that are successful;
- `last_n_mean_success`: the fraction of its last `model.success_last_n` simulator steps that are successful (default
  5; all of them if it is shorter): whether the task is achieved and kept at the end;
- `max_success`: 1 if any of its simulator steps is successful: whether the task was achieved at all.

An agent step's success is that of the last of its `action_repeat` simulator steps; `ActionRepeat` also lists each
simulator step's success in `info["simulator_successes"]`, which `mean_success`, `last_n_mean_success` and
`max_success` count.
Steps that report no success count as unsuccessful, and episodes none of whose steps reports one have none of the
metrics.
`evaluate_sold.py` writes the same metrics, their per-episode values (`episode_mean_successes`,
`episode_last_n_mean_successes`, `episode_max_successes`) and the window it used (`success_last_n`: the checkpoint's,
unless `success_last_n=...` is given).

### Static text instructions
In multi_object_fetch's Multicolor tasks the target's color changes every episode and is named only by the instruction
(e.g. "reach the turquoise object"); they need the language package of
[multi-object-fetch-with-text](https://github.com/AntoninaKOR/multi-object-fetch-with-text) (branch `dev-render-fix`),
on MuJoCo 4.1 its `dev_mujoco4` branch (see [Installation](#installation)).
An environment config's `instruction: {max_length: L}` gives the agent the episode's whole instruction from the first
step, as T5 token ids (`sold/envs/wrappers/instruction.py`); they are stored with every step in the replay buffer.
With `model.language`, the reward predictor, actor and critic read it: in every head the instruction's words attend
over each step's slots (and a null token), and the grounded words, averaged, join the step's output token
(`sold/modeling/sold/grounding.py`). SAVi and the dynamics model stay vision-only. In the presets the words are the
frozen T5-small encoder outputs of the whole sentence, cached by multi_object_fetch (`language/embeds.pkl`);
`model.language.embeddings=learned` uses learned embeddings of the ids instead.
```bash
python train_sold.py preset=reach_multicolor_s5a   # Also push_multicolor_s5a and pick_multicolor_s5a.
python train_sold.py preset=stack_onto1_fixed_s5a  # StackOnto1Fixed with the Staged reward.
python train_sold.py preset=stack_onto1_fixed_shaped_s5a  # The Shaped reward and 2 grounding layers.
python train_sold.py preset=stack_onto1_fixed_liftramp_s5a  # Shaped's, with a steep ramp over the first 3 cm of lift.
python train_sold.py preset=stack_onto1_liftramp_s5a  # The LiftRamp reward on StackOnto1, whose base block is free.
# Vision-only baseline: switch off the instruction and the heads' language together, under its own experiment name.
python train_sold.py preset=reach_multicolor_s5a model.env.instruction=null model.language=null \
    experiment=reach_multicolor_4layers_savi7_vision
python evaluate_sold.py environment@env=reach_multicolor checkpoint_path=PATH_TO_CHECKPOINT(S)
```
After each evaluation, the figure `reward_predictor_grounding` shows which slots the instruction's word pieces (rows)
attend to, the null token last.

In the Stack tasks a block falling off the table ends multi_object_fetch's episode; their environment configs set
`end_on_drop: False`, so the episode goes on to its time limit at `dropped_reward` (0) per simulator step instead. It is
then stored (an episode shorter than `sequence_length` is not), and the world model learns what the drop costs.

### Language-Table
[Language-Table](https://github.com/google-research/language-table) in the fork
[AntoninaKOR/language-table](https://github.com/AntoninaKOR/language-table), branch `dense-fixed-target` (with the
dense block2block reward, fixed targets and the T5 cache of its instructions), runs in the same conda environment
without TensorFlow:
```bash
pip install pybullet
pip install --no-deps -e PATH_TO/language-table  # Its other requirements are for its own training and datasets.
```
(its environment's other imports, absl-py, opencv-python, scipy and six, are already in the environment).
The environment suite `language_table` (`sold/envs/from_language_table.py`) names tasks
`{Block4|Block8|NChooseK}_{BlockToBlock|DenseBlockToBlock|ScaledDenseBlockToBlock}[_FixedTarget]`. As in
multi_object_fetch, episodes have a fixed length: success, which ends Language-Table's episodes, is only reported
(`info["success"]`, for the success metrics above), and the time limit ends them. Frames are the camera's whole 180x320 images resized to
`image_size`, which squashes them about 1.8:1 horizontally for square sizes. Actions are in [-1, 1], as
multi_object_fetch's, scaled to Language-Table's +-0.1 m moves of the arm.
[`language_table_block4.yaml`](./configs/environment/language_table_block4.yaml) is BLOCK_4 with a fixed target and the
dense reward, in episodes of 100 simulator steps (50 agent steps of action repeat 2), with 128x128 frames (a replay
buffer of the default 1.25M frames takes about 61 GB) and the whole instruction from the first step: `cache_path:
pkg://language_table/language/block4_block2block_t5.pkl` names the fork's T5 cache of the 1728 instructions. The preset
needs a SAVi model of Language-Table frames of the same size, e.g. with 7 slots (4 blocks, the arm, the background and a
spare one):
```bash
python generate_dataset.py experiment=language_table_block4 env.suite=language_table \
    env.name=Block4_DenseBlockToBlock_FixedTarget 'env.image_size=[128,128]' env.max_episode_steps=50 env.action_repeat=2
# At 128x128 SAVi needs about 4 times the memory of 64x64, hence batch_size 16 instead of the default 64 (raise it if
# the GPU allows). SOLD's training also encodes every batch with SAVi at full size: check its peak memory first.
python train_autoencoder.py experiment=savi_language_table_block4 dataset.batch_size=16 \
    dataset.path=../experiments/generate_dataset/language_table_block4 dataset.data_dir=TIMESTAMP
# Copy its last checkpoint to checkpoints/autoencoder/savi/language_table_block4/latest.ckpt, then:
python train_sold.py preset=language_table_block4_s5a
python train_sold.py preset=language_table_block4_scaled_s5a  # The dense reward halved before success; success 1.0.
```
A SAVi trained by SlotFormer's `SOLD_SAVi` wrapper (SOLD's SAVi modules; a `model_N.pth` and its `params.json`) becomes
such a checkpoint with [`scripts/convert_slotformer_savi.py`](./scripts/convert_slotformer_savi.py), which rebuilds the
SAVi from `params.json`, loads the weights strictly and checks that the checkpoint loads back to it (run from the
repository root):
```bash
python -m scripts.convert_slotformer_savi PATH/model_180.pth \
    checkpoints/autoencoder/savi/language_table_block4/latest.ckpt  # params.json next to the model; --action-dim 2.
```
The corrector then runs `params.json`'s iterations on every frame (2 for the Language-Table SAVi, which reconstructs
frames much worse with SOLD's default 3 on the first frame and 1 after).

## Checkpoints
Pre-trained SAVi and SOLD models are available in the [`checkpoints`](./checkpoints) directory.
The SAVi checkpoints can be used to begin training SOLD models right away.
Each checkpoint also includes corresponding TensorBoard logs, allowing you to visualize the expected training dynamics:
```bash
tensorboard --logdir checkpoints
```


## Citation
If you find this work useful, please consider citing our paper as follows:
```bibtex
@inproceedings{sold2025mosbach,
  title={SOLD: Slot Object-Centric Latent Dynamics Models for Relational Manipulation Learning from Pixels},
  author={Malte Mosbach and Jan Niklas Ewertz and Angel Villar-Corrales and Sven Behnke},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2025}
}
```
