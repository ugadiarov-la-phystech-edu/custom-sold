"""Writes fig2_instruction_memory.tex: the memory of a streamed instruction over an episode, next to the oracle's."""
WORDS = ["reach", "the", "red", "object"]
IDS = [1535, 8, 1131, 3735]
L = 8
REPEAT = 20
STEPS = [0, 1, 2, 3, 4, 5, None, 19, 20, 21, 22, 23, 24, None]  # None: a row of dots.

def heard(t):
    """The streamed token at step t (index into WORDS) or None for a pad."""
    k = t % REPEAT
    return k if k < len(WORDS) else None

dy, cw = 0.56, 0.98  # row height, memory cell width
x_t, x_tok, x_pos, x_mem = 0.0, 1.6, 3.45, 5.0
x_orc = x_mem + L * cw + 0.9
out = [r"""\documentclass[tikz,border=6pt]{standalone}
\input{style}
\begin{document}
\begin{tikzpicture}
\tikzset{mc/.style={cell,minimum width=%.2fcm,minimum height=%.2fcm}}""" % (cw, dy - 0.04)]
# Headers.
y = 0.75
out.append(r"\node[font=\bfseries] at (%.2f,%.2f) {step $t$};" % (x_t, y))
out.append(r"\node[font=\bfseries,align=center] at (%.2f,%.2f) {streamed\\[-2pt]token};" % (x_tok, y + 0.05))
out.append(r"\node[font=\bfseries,align=center] at (%.2f,%.2f) {write\\[-2pt]position};" % (x_pos, y + 0.05))
out.append(r"\node[font=\bfseries] at (%.2f,%.2f) {streamed memory $\mathbf m_t$ (reveal=stream)};"
           % (x_mem + (L - 1) * cw / 2, y + 0.55))
out.append(r"\node[font=\bfseries] at (%.2f,%.2f) {oracle memory $\mathbf m_t$ (reveal=full)};"
           % (x_orc + (L - 1) * cw / 2, y + 0.55))
for base in (x_mem, x_orc):
    for k in range(L):
        out.append(r"\node[font=\scriptsize,text=pad] at (%.2f,%.2f) {%d};" % (base + k * cw, y, k))
memory, pos = [0] * L, 0
row = 0
prev = -1
for t in STEPS:
    y = -row * dy
    row += 1
    if t is None:
        for x in (x_t, x_tok, x_pos):
            out.append(r"\node at (%.2f,%.2f) {$\vdots$};" % (x, y + 0.05))
        for base in (x_mem, x_orc):
            out.append(r"\node at (%.2f,%.2f) {$\vdots$};" % (base + (L - 1) * cw / 2, y + 0.05))
        continue
    # Advance the memory through the steps not shown.
    for s in range(prev + 1, t + 1):
        k = heard(s)
        written = None
        if k is None:
            pos = 0
        else:
            memory[pos] = k + 1  # 1-based index into WORDS; 0 = empty
            written, pos = pos, pos + 1
    prev = t
    k = heard(t)
    out.append(r"\node at (%.2f,%.2f) {%d};" % (x_t, y, t))
    if k is None:
        out.append(r"\node[font=\ttfamily\small,text=pad] at (%.2f,%.2f) {<pad>};" % (x_tok, y))
        out.append(r"\node[font=\small,text=pad] at (%.2f,%.2f) {\textrightarrow\,0};" % (x_pos, y))
    else:
        out.append(r"\node[font=\ttfamily\small] at (%.2f,%.2f) {%s};" % (x_tok, y, WORDS[k]))
        out.append(r"\node[font=\small] at (%.2f,%.2f) {%d};" % (x_pos, y, written))
    for j in range(L):
        if memory[j]:
            bold = ",line width=1.4pt" if (k is not None and j == written) else ""
            out.append(r"\node[mc,fill=encoder!55%s] at (%.2f,%.2f) {%s};"
                       % (bold, x_mem + j * cw, y, WORDS[memory[j] - 1]))
        else:
            out.append(r"\node[mc,fill=white,text=pad] at (%.2f,%.2f) {0};" % (x_mem + j * cw, y))
        if j < len(WORDS):
            out.append(r"\node[mc,fill=encoder!55] at (%.2f,%.2f) {%s};" % (x_orc + j * cw, y, WORDS[j]))
        else:
            out.append(r"\node[mc,fill=white,text=pad] at (%.2f,%.2f) {0};" % (x_orc + j * cw, y))
y_end = -row * dy
# Annotations on the right of the streamed memory.
note_x = x_orc + L * cw + 0.2
out.append(r"""\draw[decorate,decoration={brace,amplitude=4pt,mirror},line width=0.7pt]
  (%.2f,%.2f) -- (%.2f,%.2f) node[midway,left=5pt,note,align=right] {heard one token\\per step};"""
           % (x_t - 0.55, 0.25, x_t - 0.55, -3 * dy - 0.25))
out.append(r"""\draw[decorate,decoration={brace,amplitude=4pt,mirror},line width=0.7pt]
  (%.2f,%.2f) -- (%.2f,%.2f) node[midway,left=5pt,note,align=right] {repeat every\\%d steps};"""
           % (x_t - 0.55, -8 * dy + 0.25, x_t - 0.55, -11 * dy - 0.25, REPEAT))
ids = ", ".join(r"\texttt{%s}\,=\,%d" % (w, i) for w, i in zip(WORDS, IDS))
out.append(r"""\node[note,anchor=north west,text width=%.2fcm] at (%.2f,%.2f) {%%
  The memory holds raw T5 token ids (%s; 0 = empty), shown here as words. A token is written at the write position,
  which then advances; a pad moves it back to 0, so each repeat of the instruction rewrites the same ids and the memory
  stays constant once the instruction has been heard. Some words take two ids (\texttt{dodger} = \texttt{dodge} + \texttt{r}),
  so instructions have 4 to 8 ids. Each step's memory is stored in the replay buffer with its frame.
  The oracle writes the whole instruction at the reset.};"""
           % (x_orc + L * cw - x_t + 0.3, x_t - 0.6, y_end + 0.1, ids))
out.append(r"\end{tikzpicture}" "\n" r"\end{document}")
open("fig2_instruction_memory.tex", "w").write("\n".join(out) + "\n")
