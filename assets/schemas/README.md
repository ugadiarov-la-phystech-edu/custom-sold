# Schemas of the static-instruction SOLD (S5a, text as query; branch static-s5a-indep)

TikZ figures in the style of TextOCVP's README figures. Build all (or some) with `bash build.sh [fig1_overview ...]`
(pdflatex, pdftoppm): each `figN_*.tex` gives `figN_*.pdf` and a 200 dpi `figN_*.png`.

## The architecture in six parts

The black numbered badges in the figures refer to these parts.

1. **Vision (SAVi).** A pretrained SAVi turns each frame into $K$ object slots: frozen on Language-Table, fine-tuned with
   a small learning rate in the Stack and Pick Multicolor runs (`finetune_autoencoder`).
2. **Static instruction.** Chosen at every reset and given whole from the first step as T5 token ids padded with 0
   (`StaticInstruction`); every step stored in the replay buffer carries its episode's ids, and a training sequence
   reads those of its first step.
3. **Instruction Encoder.** The frozen T5-small encoder outputs of the sentence, read from a cache, projected to 256
   with learned positions, then one Word Layer and RMSNorm: the word tokens $\mathbf W$.
4. **Grounding** (`TextSlotCrossAttention`). At every step the words attend over the step's slot tokens and a learned
   null token, then an MLP; the real words are averaged into $\mathbf g_t$. Output projections start at zero, so
   $\mathbf g_t$ starts as the mean of the encoded words.
5. **Slot Aggregation Transformer.** Each step's slot tokens plus an [out] token (learned vector + $\mathbf g_t$);
   4 pre-norm layers, causal over steps with ALiBi; each step's prediction is read from its [out] token.
6. **Who reads the instruction.** The reward predictor, the actor and the critic (and its EMA target), each with its
   own encoder and grounding; the dynamics model (OCVP) and SAVi do not.

Collection is independent per environment (the "indep"): each environment ends and restarts its episodes on its own.

## Figures

| Figure | Parts | Shows | Code |
|---|---|---|---|
| `fig1_overview` | 1–6 | frames through SAVi; the whole instruction, given at the reset, through the Instruction Encoder; its words grounded in every step's slots, into the heads; imagination | `sold/envs/wrappers/instruction.py`, `sold/train_sold.py` (`training_step`, `imagine_ahead`, `select_action`) |
| `fig2_static_instruction` | 2 | the instruction ids stored with every step of two episodes, the ids a training sequence reads, the T5 cache | `StaticInstruction`, `sold/utils/training.py`, `sold/utils/t5_cache.py` |
| `fig3_conditioned_head` | 3, 4, 5 | Instruction Encoder, Grounding (TextSlotCrossAttention) and Slot Aggregation Transformer of one head, block by block | `sold/modeling/sold/language.py`, `grounding.py`, `slot_aggregation_transformer.py`, `prediction.py`, `configs/train_sold.yaml`, `configs/preset/*_s5a.yaml` |
| `fig4_attention_mask` | 5 | which tokens attend to which, where the grounded instruction g_t can reach | `sold/modeling/attention_mask.py` (`AlibiMask`) |
| `fig5_grounding` | 4 | how grounding works: the blocks; the cross-attention of one step as a word-by-slot matrix (illustrative weights), the null token, the update and the mean; the same words over each step's slots | `sold/modeling/sold/grounding.py` |
| `fig6_slot_aggregation` | 5, 6 | the tokens of each step, the causal ALiBi attention over a sequence, the [out] readout (`start`, `index`); a table of which modules read the instruction, with their outputs and losses | `sold/modeling/sold/slot_aggregation_transformer.py`, `prediction.py`, `sold/train_sold.py` |
| `fig7_training` | 6 | one update (SAVi fine-tuning, dynamics, reward, critic target), imagination with the actor, the actor and critic losses, and acting in 12 environments into the replay buffer | `sold/train_sold.py`, `sold/rl/losses.py`, `sold/utils/training.py` |
| `fig8_independent_episodes` | — | episodes of several environments on one time line: early ends, per-environment resets and instructions, `is_first`, skipped short episodes | `sold/utils/episode_runner.py`, `sold/envs/vector.py`, `sold/data/ring_buffer.py` |

The sizes are those of the S5a presets: token_dim 256, 8 heads, hidden_dim 512, 4 transformer layers per head, T5
embeddings, one Word Layer (`model.language.num_layers`) and one grounding block (`model.language.grounding_layers`;
2 in the Stack run). `fig2_static_instruction.tex` and `fig4_attention_mask.tex` are generated: edit `gen_fig2.py` /
`gen_fig4.py` and run them with python3. `frames/` holds ReachRed frames cut from `assets/savi_reach_red.png`;
`style.tex` the shared look (including the `badge` style).
