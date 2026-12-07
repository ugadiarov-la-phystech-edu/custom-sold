# Schemas of the streamed-instruction SOLD (branch multimodal-a2)

TikZ figures in the style of TextOCVP's README figures. Build all (or some) with `./build.sh [fig1_overview ...]`
(pdflatex, pdftoppm): each `figN_*.tex` gives `figN_*.pdf` and a 200 dpi `figN_*.png`.

| Figure | Shows | Code |
|---|---|---|
| `fig1_overview` | frames through SAVi, streamed tokens through the instruction memory and Language Encoder, into the heads; imagination | `sold/envs/wrappers/language.py`, `sold/train_sold.py` (`imagination_tokens`, `select_action`) |
| `fig2_instruction_memory` | the memory over an episode, streamed vs oracle, with T5 ids | `LanguageMemory`, multi_object_fetch `LanguageWrapper` (dev-render-fix) |
| `fig3_conditioned_head` | Language Encoder and Slot Aggregation Transformer of one head | `sold/modeling/sold/language.py`, `slot_aggregation_transformer.py`, `prediction.py`, `configs/train_sold.yaml` |
| `fig4_attention_mask` | which tokens attend to which, where l_t can reach | `sold/modeling/attention_mask.py` (`AlibiMask`) |

`fig2_instruction_memory.tex` and `fig4_attention_mask.tex` are generated: edit `gen_fig2.py` / `gen_fig4.py` and run
them with python3. `frames/` holds ReachRed frames cut from `assets/savi_reach_red.png`; `style.tex` the shared look.
