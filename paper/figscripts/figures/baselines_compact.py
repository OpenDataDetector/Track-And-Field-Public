"""Compact model table for the main text (tables/baselines.tex), from tables/baselines.json written by baselines.py:
model, attention neighbourhood, decoder or head, trainable parameters and training data. The full configuration
(encoder, position encoding, loss, track building, hit filter) is tables/baselines_full.tex in the appendix.

  python paper/plot.py baselines_compact
"""
import json

from figscripts.utils.paper_paths import PAPER

TABLES = PAPER / 'tables'
rows = json.loads((TABLES / 'baselines.json').read_text())
lines = [r'\begin{table}', r'\centering', r'\small',
         r'\caption{Compared models. Trainable parameters exclude the hit filter. The full configuration of each model'
         r' is listed in Table~\ref{tab:baselines_full}.}', r'\label{tab:baselines}',
         r'\renewcommand{\arraystretch}{1.15}',
         r'\begin{tabularx}{\textwidth}{>{\raggedright}p{0.22\textwidth}>{\raggedright}X>{\raggedright}X'
         r'>{\raggedleft}p{0.085\textwidth}>{\raggedright\arraybackslash}p{0.16\textwidth}}', r'\toprule',
         r'Model & Attention neighbourhood & Decoder or head & Params & Training \\', r'\midrule']
for label, row in rows.items():
    lines.append(f"{label} & {row['hood']} & {row['decoder']} & {row['params']} & {row['training']} \\\\")
lines += [r'\bottomrule', r'\end{tabularx}', r'\end{table}', '']
(TABLES / 'baselines.tex').write_text('\n'.join(lines))
print('baselines_compact:', len(rows), 'models')
