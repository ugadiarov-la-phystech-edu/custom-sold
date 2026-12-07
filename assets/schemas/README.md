# Schemas of the static-instruction SOLD (S5a, text as query; branch static-s5a-indep)

TikZ figures in the style of TextOCVP's README figures. Build all (or some) with `bash build.sh [fig1_overview ...]`
(pdflatex, pdftoppm): each `figN_*.tex` gives `figN_*.pdf` and a 200 dpi `figN_*.png`.

| Figure | Shows | Code |
|---|---|---|
| `fig1_overview` | frames through SAVi; the whole instruction, given at the reset, through the Instruction Encoder; its words grounded in every step's slots, into the heads; imagination | `sold/envs/wrappers/instruction.py`, `sold/train_sold.py` (`training_step`, `imagine_ahead`, `select_action`) |
| `fig2_static_instruction` | the instruction ids stored with every step of two episodes, the ids a training sequence reads, the T5 cache | `StaticInstruction`, `sold/utils/training.py`, `sold/utils/t5_cache.py` |
| `fig3_conditioned_head` | Instruction Encoder, Grounding (TextSlotCrossAttention) and Slot Aggregation Transformer of one head | `sold/modeling/sold/language.py`, `grounding.py`, `slot_aggregation_transformer.py`, `prediction.py`, `configs/train_sold.yaml`, `configs/preset/*_s5a.yaml` |
| `fig4_attention_mask` | which tokens attend to which, where the grounded instruction g_t can reach | `sold/modeling/attention_mask.py` (`AlibiMask`) |

The sizes are those of the S5a presets: token_dim 256, 8 heads, hidden_dim 512, 4 transformer layers per head, T5
embeddings, one Word Layer (`model.language.num_layers`) and one grounding block (`model.language.grounding_layers`;
2 in the Stack run). `fig2_static_instruction.tex` and `fig4_attention_mask.tex` are generated: edit `gen_fig2.py` /
`gen_fig4.py` and run them with python3. `frames/` holds ReachRed frames cut from `assets/savi_reach_red.png`;
`style.tex` the shared look.
