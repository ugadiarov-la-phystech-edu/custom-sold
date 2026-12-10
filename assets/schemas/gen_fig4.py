"""Writes fig4_attention_mask.tex from the rule in sold.modeling.attention_mask.AlibiMask: a query at step i sees keys
of steps j <= i, except the [out] (and register) tokens of earlier steps; ALiBi adds slope * j to the scores, i.e.
penalizes keys by slope * (i - j). Each step's [out] token carries g_t, the instruction grounded in that step's slots
(sold.modeling.sold.grounding.TextSlotCrossAttention, added in SlotAggregationTransformer._encode)."""
K, T = 3, 3  # slots per step, steps shown
names = [r"s_{%d}" % (k + 1) for k in range(K)] + [r"\mathrm{o}"]
tokens = [(t, k) for t in range(T) for k in range(K + 1)]  # k == K: the [out] token
step_label = {0: "t{-}2", 1: "t{-}1", 2: "t"}
cs = 0.62  # cell size

def visible(i, j):
    (ti, _), (tj, kj) = tokens[i], tokens[j]
    if tj > ti:
        return False
    if ti > tj and kj == K:  # [out] tokens of earlier steps
        return False
    return True

shade = {0: 85, 1: 50, 2: 25}  # by steps back, as ALiBi's penalty grows
out = [r"""\documentclass[tikz,border=6pt]{standalone}
\input{style}
\begin{document}
\begin{tikzpicture}"""]
n = len(tokens)
for i in range(n):
    for j in range(n):
        x, y = j * cs, -i * cs
        ti, tj = tokens[i][0], tokens[j][0]
        if visible(i, j):
            color = "attn!%d!white" % shade[ti - tj]
            out.append(r"\fill[%s] (%.2f,%.2f) rectangle ++(%.2f,%.2f);" % (color, x, y, cs, -cs))
            if tokens[j][1] == K:  # a visible [out] key: its own step's, carrying g_t
                out.append(r"\node[font=\scriptsize,text=langvec] at (%.2f,%.2f) {$\mathbf g$};" % (x + cs / 2, y - cs / 2))
        else:
            out.append(r"\fill[black!6] (%.2f,%.2f) rectangle ++(%.2f,%.2f);" % (x, y, cs, -cs))
out.append(r"\draw[black!25,line width=0.3pt] (0,0) grid[step=%.2f] (%.2f,%.2f);" % (cs, n * cs, -n * cs))
for t in range(T + 1):
    c = t * (K + 1) * cs
    out.append(r"\draw[line width=1pt] (%.2f,0) -- (%.2f,%.2f);" % (c, c, -n * cs))
    out.append(r"\draw[line width=1pt] (0,%.2f) -- (%.2f,%.2f);" % (-c, n * cs, -c))
# Outline the [out] rows: what the readout token sees.
for t in range(T):
    r = t * (K + 1) + K
    out.append(r"\draw[outtok,line width=1.4pt] (0,%.2f) rectangle (%.2f,%.2f);" % (-r * cs, n * cs, -(r + 1) * cs))
# Token labels.
for idx, (t, k) in enumerate(tokens):
    lab = names[k]
    color = ",text=outtok" if k == K else ""
    out.append(r"\node[font=\footnotesize%s] at (%.2f,0.28) {$%s$};" % (color, idx * cs + cs / 2, lab))
    out.append(r"\node[font=\footnotesize,anchor=east%s] at (-0.08,%.2f) {$%s$};" % (color, -idx * cs - cs / 2, lab))
for t in range(T):
    c0, c1 = t * (K + 1) * cs, (t + 1) * (K + 1) * cs
    out.append(r"\draw[decorate,decoration={brace,amplitude=4pt},line width=0.7pt] (%.2f,0.55) -- (%.2f,0.55) "
               r"node[midway,above=4pt,font=\footnotesize] {step $%s$};" % (c0 + 0.05, c1 - 0.05, step_label[t]))
    out.append(r"\draw[decorate,decoration={brace,amplitude=4pt,mirror},line width=0.7pt] (-0.75,%.2f) -- (-0.75,%.2f) "
               r"node[midway,left=4pt,font=\footnotesize] {step $%s$};" % (-c0 - 0.05, -c1 + 0.05, step_label[t]))
out.append(r"\node[font=\normalsize] at (%.2f,1.65) {keys};" % (n * cs / 2))
out.append(r"\node[font=\normalsize,rotate=90] at (-2.55,%.2f) {queries};" % (-n * cs / 2))
# Legend and notes.
lx = n * cs + 0.7
legend = [("attn!85!white", "visible, same step"), ("attn!50!white", "visible, 1 step back"),
          ("attn!25!white", "visible, 2 steps back"), ("black!6", "masked")]
for k, (color, text) in enumerate(legend):
    y = -0.2 - 0.55 * k
    out.append(r"\fill[%s,draw=black!40] (%.2f,%.2f) rectangle ++(0.4,-0.4);" % (color, lx, y))
    out.append(r"\node[anchor=west,font=\footnotesize] at (%.2f,%.2f) {%s};" % (lx + 0.5, y - 0.2, text))
out.append(r"""\node[note,anchor=north west,text width=7.4cm] at (%.2f,%.2f) {%%
  Rows are queries, columns keys: one head of one layer of a head's Slot Aggregation Transformer, shown for
  $K=3$ slots and the steps $t{-}2..t$ (the real mask covers all steps and slots). Shades show ALiBi's bias: a key
  $j$ steps back is penalized by $\mathrm{slope}_h\cdot j$, with a different slope per head ($2^{-1/2}, 2^{-1}, \dots, 2^{-4}$ for 8 heads).\\[3pt]
  \textcolor{outtok}{\textbf{[out] rows}} (the readout): slots of steps $\le t$ and the step's own [out] token, never
  an earlier step's [out].\\[3pt]
  $\textcolor{langvec}{\mathbf g}$: the [out] token carries $\mathbf g_t$, the instruction grounded in step $t$'s
  slots (the learned [out] token plus $\mathbf g_t$). The slots of step $t$ also see it, so from the second layer on,
  $\mathbf g_{t'}$ of earlier steps can reach later [out] tokens through those slots.};"""
           % (lx, -2.6))
out.append(r"\node[badge] at (-2.55,1.65) {5};")
out.append(r"\end{tikzpicture}" "\n" r"\end{document}")
open("fig4_attention_mask.tex", "w").write("\n".join(out) + "\n")
