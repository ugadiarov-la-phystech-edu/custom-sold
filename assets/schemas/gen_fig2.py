"""Writes fig2_static_instruction.tex: the static instruction ids stored with every step of two episodes of one
environment (sold.envs.wrappers.instruction.StaticInstruction, sold.utils.training), the sequence a training batch reads
them from (sold.train_sold.SOLDModule.training_step) and the T5 cache they come from (sold.utils.t5_cache). The ids are
multi_object_fetch's language/embeds.pkl entries."""
EPISODES = [  # (instruction, its T5 tokens, their ids)
    ("reach the red object", ["reach", "the", "red", "object"], [1535, 8, 1131, 3735]),
    ("reach the dodger blue object", ["reach", "the", "dodge", "r", "blue", "object"], [1535, 8, 26841, 52, 1692, 3735]),
]
L = 8  # max_length of ReachMulticolor, PushMulticolor and PickMulticolor (configs/environment/reach_multicolor.yaml)
ROWS = [(0, 0), (0, 1), (0, 2), (0, None), (0, 18), (0, None), (0, 49), (1, 0), (1, 1), (1, None)]  # (episode, step)
SEQUENCE = (1, 4)  # rows of the training sequence shown (steps 1..18 of the first episode)

dy, cw = 0.56, 1.02  # row height, id cell width
x_t, x_ep, x_ids = 0.0, 1.55, 3.7
out = [r"""\documentclass[tikz,border=6pt]{standalone}
\input{style}
\begin{document}
\begin{tikzpicture}
\tikzset{mc/.style={cell,minimum width=%.2fcm,minimum height=%.2fcm}}""" % (cw, dy - 0.04)]
y = 0.75
out.append(r"\node[font=\bfseries] at (%.2f,%.2f) {step $t$};" % (x_t, y))
out.append(r"\node[font=\bfseries] at (%.2f,%.2f) {episode};" % (x_ep, y))
out.append(r"\node[font=\bfseries] at (%.2f,%.2f) {instruction ids $\mathbf c$ stored with the frame $\mathbf X_t$};"
           % (x_ids + (L - 1) * cw / 2, y + 0.55))
for k in range(L):
    out.append(r"\node[font=\scriptsize,text=pad] at (%.2f,%.2f) {%d};" % (x_ids + k * cw, y, k))
fills = ["encoder!55", "parse!70"]
for row, (episode, t) in enumerate(ROWS):
    y = -row * dy
    if t is None:
        for x in (x_t, x_ep):
            out.append(r"\node at (%.2f,%.2f) {$\vdots$};" % (x, y + 0.05))
        out.append(r"\node at (%.2f,%.2f) {$\vdots$};" % (x_ids + (L - 1) * cw / 2, y + 0.05))
        continue
    out.append(r"\node at (%.2f,%.2f) {%d};" % (x_t, y, t))
    out.append(r"\node at (%.2f,%.2f) {%s};" % (x_ep, y, "A" if episode == 0 else "B"))
    tokens = EPISODES[episode][1]
    for k in range(L):
        if k < len(tokens):
            out.append(r"\node[mc,fill=%s] at (%.2f,%.2f) {%s};" % (fills[episode], x_ids + k * cw, y, tokens[k]))
        else:
            out.append(r"\node[mc,fill=white,text=pad] at (%.2f,%.2f) {0};" % (x_ids + k * cw, y))
# The episode boundary: a reset gives a new instruction.
yb = -6.5 * dy
out.append(r"\draw[line width=1pt,dashed,black!60] (%.2f,%.2f) -- (%.2f,%.2f);" % (x_t - 0.5, yb, x_ids + (L - 0.5) * cw + 0.1, yb))
out.append(r"\node[note,anchor=west,inner sep=2pt] at (%.2f,%.2f) {reset: a new instruction};"
           % (x_ids + L * cw + 0.05, yb))
# Left braces: the two episodes.
out.append(r"""\draw[decorate,decoration={brace,amplitude=4pt,mirror},line width=0.7pt]
  (%.2f,%.2f) -- (%.2f,%.2f) node[midway,left=5pt,note,align=right] {A: `reach the\\red object'\\(50 steps)};"""
           % (x_t - 0.55, 0.25, x_t - 0.55, -6 * dy - 0.25))
out.append(r"""\draw[decorate,decoration={brace,amplitude=4pt,mirror},line width=0.7pt]
  (%.2f,%.2f) -- (%.2f,%.2f) node[midway,left=5pt,note,align=right] {B: `reach the\\dodger blue object'};"""
           % (x_t - 0.55, -7 * dy + 0.25, x_t - 0.55, -9 * dy - 0.25))
# Right brace: a training sequence and the ids it reads.
x_seq = x_ids + L * cw - 0.4
y0, y1 = -SEQUENCE[0] * dy + 0.25, -SEQUENCE[1] * dy - 0.25
out.append(r"\draw[outtok,line width=1.4pt,rounded corners=2pt] (%.2f,%.2f) rectangle (%.2f,%.2f);"
           % (x_ids - cw / 2 - 0.06, -SEQUENCE[0] * dy + dy / 2 - 0.02, x_ids + (L - 0.5) * cw + 0.06,
              -SEQUENCE[0] * dy - dy / 2 + 0.02))
out.append(r"""\draw[decorate,decoration={brace,amplitude=4pt},line width=0.7pt]
  (%.2f,%.2f) -- (%.2f,%.2f) node[midway,right=6pt,note,align=left,text width=6.2cm] {a training sequence: 18 steps (3 context, 15 imagined) within one episode; it reads the ids
  of its first step, outlined: \texttt{batch["instruction"][:, 0]}};"""
           % (x_seq + 0.55, y0, x_seq + 0.55, y1))
# The T5 cache.
y_end = -len(ROWS) * dy
xc = x_ids + L * cw + 0.75
ids = [r"\texttt{%s}\,$\to$\,[%s]" % (s, ", ".join(map(str, i))) for s, _, i in EPISODES]
out.append(r"""\node[draw,line width=0.8pt,rounded corners=5pt,fill=inset,anchor=north west,text width=8.2cm,
  font=\sffamily\footnotesize,align=left,inner sep=6pt] (cache) at (%.2f,%.2f) {%%
  \textbf{\normalsize T5 cache} (\texttt{sold/utils/t5\_cache.py}): for each sentence, its T5 ids and the frozen T5-small
  encoder outputs (one 512-d vector per id):\\[3pt]
  %s\quad$4\times512$\\%s\quad$6\times512$\\[3pt]
  The outputs are contextual: \texttt{red} differs between `reach the red object' and `push the red object'
  (cosine 0.86).\\[3pt]
  multi\_object\_fetch's \texttt{language/embeds.pkl}: 375 sentences; Reach, Push and Pick Multicolor's take 4 to 8
  ids (max\_length 8), Stack's up to 13 (max\_length 13). Language-Table BLOCK\_4: the fork's
  \texttt{block4\_block2block\_t5.pkl}, 1728 sentences, max\_length 12.};"""
           % (xc - 0.1, -7.1 * dy, ids[0], ids[1]))
out.append(r"""\node[note,anchor=north west,text width=%.2fcm] at (%.2f,%.2f) {%%
  The instruction is chosen at every reset and given whole from the first step: \texttt{StaticInstruction} looks up its
  ids in the cache and pads them with 0 to max\_length. Some words take two ids (\texttt{dodger} = \texttt{dodge} +
  \texttt{r}), so these instructions have 4 to 8 ids. Every step stored in the replay buffer carries its episode's ids;
  with several environments, each restarts on its own and gets its own instruction.};"""
           % (x_ids + L * cw - x_t + 0.6, x_t - 0.6, y_end + 0.1))
out.append(r"\node[badge] at (%.2f,1.3) {2};" % (x_t - 1.3))
out.append(r"\end{tikzpicture}" "\n" r"\end{document}")
open("fig2_static_instruction.tex", "w").write("\n".join(out) + "\n")
