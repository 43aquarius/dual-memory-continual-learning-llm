"""Patch paper/main.tex to render Algorithm 1 with native LaTeX booktabs (no algorithm.sty needed) and rebuild."""
import subprocess

p = "paper/main.tex"
s = open(p, encoding="utf-8").read()
s = s.replace("\\usepackage{algorithm}\n\\usepackage{algorithmic}\n", "")

old_alg = s[s.index("\\begin{algorithm}[t]"):s.index("\\end{algorithm}") + len("\\end{algorithm}")]
new_alg = r"""\begin{figure}[t]
\centering
\small
\begin{tabular}{p{0.96\linewidth}}
\toprule
\textbf{Algorithm 1:} H1.3 Rectified Benna-Fusi Consolidation + Sleep-Interleaved Sparse Memory \\
\midrule
\textbf{Require:} Frozen LLM $\mathcal{M}$ with sparse memory layers $\{(\mathbf{K}_\ell, \mathbf{V}_\ell)\}$ at layers $L/2, 3L/4$; calibrated background counts $b_m$; episodic buffer $\mathcal{B}\leftarrow\emptyset$; consolidated archive $\mathcal{A}\leftarrow\emptyset$; sleep period $P=50$; replay ratio $\rho=0.30$. \\
\textbf{1:} \textbf{for} step $t = 1, \dots, T$ \textbf{do} \\
\textbf{2:} \quad \textbf{for each} $e \in \mathcal{B}$ \textbf{do} $\Phi \leftarrow c\max(0, e.u_f - e.u_s)$; update $e.u_f, e.u_s$ via Eq.~(2); if $e.u_s \ge \theta_{\mathrm{cons}}$ set $e.\text{ready}\leftarrow\text{True}$. \\
\textbf{3:} \quad \textbf{for each} incoming observation $(id, q, a)$ at step $t$ \textbf{do} \\
\textbf{4:} \qquad \textbf{if} $id \notin \mathcal{A}$ \textbf{then} $e.u_f \leftarrow \min(e.u_f+1, u_{\max})$ if $id \in \mathcal{B}$ else insert $(id, q, a, u_f{=}1, u_s{=}0)$ into $\mathcal{B}$. \\
\textbf{5:} \quad \textbf{if} $t \bmod P = 0$ \textbf{then} \\
\textbf{6:} \qquad $\mathcal{C}_{\mathrm{new}} \leftarrow \{e \in \mathcal{B} : e.\text{ready}\}$; move $\mathcal{C}_{\mathrm{new}}$ from $\mathcal{B}$ to $\mathcal{A}$; prune $\{e \in \mathcal{B} : e.u_f, e.u_s < \theta_{\mathrm{prune}}\}$. \\
\textbf{7:} \qquad \textbf{if} $\mathcal{C}_{\mathrm{new}} \neq \emptyset$ \textbf{then} \\
\textbf{8:} \quad\qquad Sample $\mathcal{C}_{\mathrm{rep}} \subset \mathcal{A}\setminus\mathcal{C}_{\mathrm{new}}$ of size $\max(4, \lfloor \rho|\mathcal{A}\setminus\mathcal{C}_{\mathrm{new}}|\rfloor)$; $\mathcal{S}\leftarrow\text{Shuffle}(\mathcal{C}_{\mathrm{new}} \cup \mathcal{C}_{\mathrm{rep}})$. \\
\textbf{9:} \quad\qquad Forward $\mathcal{S}$ (no grad) to collect hidden states strictly over \texttt{Answer:} boundary + answer tokens. \\
\textbf{10:} \quad\qquad Select top-$t$ ($65\%$) slots per layer by $f_m / b_m^{1.15}$; mask $\nabla \mathbf{V}_\ell$ to selected slots. \\
\textbf{11:} \quad\qquad Run $S_{\mathrm{sleep}}=24$ masked AdamW steps on $\mathbf{V}_\ell$ with answer-only cross-entropy loss. \\
\textbf{12:} \textbf{end for} \\
\bottomrule
\end{tabular}
\label{alg:h13}
\end{figure}"""

s = s.replace(old_alg, new_alg)
s = s.replace("Algorithm~\\ref{alg:h13}", "Algorithm~1")
open(p, "w", encoding="utf-8").write(s)
subprocess.run(["python3", "scripts/build_v2_0_final.py"], check=True)
