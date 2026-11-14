# SOLD: Slot-Attention for Object-centric Latent Dynamics

**[AIS, University of Bonn](https://www.ais.uni-bonn.de/index.html)**

[Malte Mosbach](https://maltemosbach.github.io/)&ast;, [Jan Niklas Ewertz]()&ast;, [Angel Villar-Corrales](http://angelvillarcorrales.com/templates/home.php), [Sven Behnke](https://www.ais.uni-bonn.de/behnke/)

[[`Paper`](https://arxiv.org/abs/2410.08822)] &nbsp; [[`Website`](https://slot-latent-dynamics.github.io/)] &nbsp; [[`BibTeX`](https://slot-latent-dynamics.github.io/bibtex.txt)]

**Slot-Attention for Object-centric Latent Dynamics (SOLD)** is a model-based reinforcement learning algorithm operating on a structured latent representation in its world model.

![SOLD Overview](assets/sold_overview.png)


[//]: # (<img src="docs/sample_rollout.png" width="100%"><br/>)

## Installation
### Conda
Start by installing the [multi-object-fetch](https://github.com/maltemosbach/multi-object-fetch) environment suite.
Then add the SOLD dependencies to the conda environment by running:
```bash
conda env update -n mof -f apptainer/environment.yml
```
Then install this repository's `sold` package into the environment (editable, so changes apply directly):
```bash
pip install --no-deps -e .
```

### Apptainer
Alternatively, we provide an [`Apptainer`](apptainer/multi_object_fetch.def) build file to simplify installation.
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
files (about 15 GB) next to each checkpoint, for runs whose log directory may be deleted. Checkpoints of older runs do not
point to their buffer: rebuild its `bookkeeping.pt` with `scripts/rebuild_replay_buffer_bookkeeping.py` and pass the
directory as `replay_buffer=DIR`.

`model.optimization.autoencoder.warmup=True` raises SAVi's learning rate linearly from 0 over the first 300 updates
(`warmup_updates`) of a run with `model.finetune_autoencoder=True`, fresh or resumed; it is off by default. The other
models have the same switch, with `warmup_updates` 0, so turning it on for them needs `warmup_updates` too.

By default 8 environments are stepped in parallel, each in its own process, with batched action selection;
`num_envs=1` steps a single environment in the main process:
```bash
python train_sold.py preset=push_red num_envs=1
```
The number of updates per environment step stays the same, so runs remain comparable. The environments' episodes must
end together (multi_object_fetch episodes always last `max_episode_steps`). Evaluation runs at the first episode end after
each `eval_freq` env steps, which with N environments can be up to `N * max_episode_steps` later.

### Text instructions

In multi_object_fetch's Multicolor tasks the target's color is named only in the episode's instruction, which the
environment streams one token per step (`multi_object_fetch.language`; install the `dev-render-fix` branch of
multi-object-fetch-with-text). An environment config's `language` adds the instruction heard so far to the observations
(`sold/envs/wrappers/language.py`), and `model.language` lets the reward predictor, actor and critic read it, while SAVi
and the dynamics model stay visual:
```bash
python train_sold.py preset=reach_multicolor                                         # streamed instruction
python train_sold.py preset=reach_multicolor model.env.language.reveal=full          # oracle: the whole instruction from step 0
python train_sold.py preset=reach_multicolor model.env.language=null model.language=null  # vision only
```
`preset=push_multicolor` and `preset=pick_multicolor` do the same for PushMulticolor and PickMulticolor with the PushRed
SAVi frozen, in PushRed's and PickRed's 50-step episodes (Reach Multicolor keeps the fork's 50 steps, twice ReachRed's
25; `model.env.max_episode_steps=25` matches ReachRed).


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
