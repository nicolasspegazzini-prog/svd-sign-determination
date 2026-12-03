"""Assemble the LaTeX source of the manuscript from its Markdown master.

Body prose is converted by convert.inline(). Equations, tables and figures are
emitted from explicit rules here, because those are where an automatic converter
introduces errors that compile cleanly and read wrongly.

No TeX comments are written: announcements in arXiv source are permanent.
"""
import re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import inline

HERE = os.path.dirname(os.path.abspath(__file__))
MD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'asp_sign_draft_v9d.md')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'tex', 'sign_conventions.tex')

EQ = {
 '1': r'\mathbf{X}=\mathbf{U}\mathbf{S}\mathbf{V}^{\mathsf{T}}'
      r'=\sum_{k} s_{k}\,\mathbf{u}_{k}\mathbf{v}_{k}^{\mathsf{T}}',
 '2': r'\mathbf{X}=(\mathbf{U}\mathbf{D})\,\mathbf{S}\,(\mathbf{V}\mathbf{D})^{\mathsf{T}}',
 '3': r'\mu_{k}=\frac{\bigl|\,|\max \mathbf{v}_{k}|-|\min \mathbf{v}_{k}|\,\bigr|}'
      r'{|\max \mathbf{v}_{k}|+|\min \mathbf{v}_{k}|}',
 '4': r's_{R}=\sum_{i}\operatorname{sign}(p_{i})\,p_{i}^{2},\quad \mathbf{p}=\mathbf{X}\mathbf{v}_{k};'
      r'\qquad s_{L}=\sum_{j}\operatorname{sign}(q_{j})\,q_{j}^{2},\quad \mathbf{q}=\mathbf{X}^{\mathsf{T}}\mathbf{u}_{k}',
 '5': r'\pi_{R}=\frac{|s_{R}|}{s_{k}^{2}},\qquad \pi_{L}=\frac{|s_{L}|}{s_{k}^{2}}',
 '6': r'\mu_{\mathrm{rec}}=\frac{|\pi_{L}-\pi_{R}|}{\pi_{L}+\pi_{R}},'
      r'\qquad\text{evaluated only when } s_{L}s_{R}<0',
}

# Width of each figure as a fraction of the text width. Figures 2 and 3 are
# drawn for one journal column; at the full width of this page they would take
# a page each.
FIG_WIDTH = {'2': 0.70, '3': 0.70}
# No section is numbered (secnumdepth 0 in the preamble), as in the journal. The
# end-matter sections are starred as well, and so are their subsections.
UNNUMBERED = ('Acknowledgments', 'Statements and Declarations', 'Code and data availability', 'References')
SI_TITLE = 'Supplemental Material'

PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{caption}
\captionsetup{labelsep=period}
\usepackage[margin=2.5cm]{geometry}
\usepackage[hidelinks]{hyperref}
\usepackage[superscript,nomove]{cite}
\renewcommand{\citepunct}{,}
\makeatletter\renewcommand{\@biblabel}[1]{#1.}\makeatother
\emergencystretch=1em
\setcounter{secnumdepth}{0}
\captionsetup{font=small,labelfont=bf}
\setlength{\parskip}{0.4em}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.15}
\title{\bfseries @@TITLE@@}
\author{Nicolas Spegazzini\\[2pt]
\normalsize VTT Technical Research Centre of Finland Ltd.,
Optical Sensing Systems,\\
\normalsize Kaitov\"ayl\"a 1, FI-90571 Oulu, Finland\\[2pt]
\normalsize\texttt{nicolas.spegazzini@vtt.fi}}
\date{}
\begin{document}
\maketitle
"""


def table_to_latex(block, label, caption, num):
    rows = [r for r in block.strip().split('\n') if r.strip().startswith('|')]
    cells = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows]
    header, body = cells[0], cells[2:]
    n = len(header)
    align = 'l' + 'c' * (n - 1)
    wide = n > 6
    out = [r'\begin{table}[htbp]', r'\centering',
           r'\scriptsize' if wide else r'\small',
           r'\caption*{\textbf{Table ' + num + '.} ' + inline(caption) + '}', r'\label{' + label + '}']
    if wide:
        out.append(r'\resizebox{\textwidth}{!}{%')
    out += [r'\begin{tabular}{' + align + '}', r'\toprule',
           ' & '.join(inline(h) for h in header) + r' \\', r'\midrule']
    for row in body:
        row = (row + [''] * n)[:n]
        out.append(' & '.join(inline(c) if c not in ('—', '-') else '---'
                              for c in row) + r' \\')
    out += [r'\bottomrule', r'\end{tabular}']
    if wide:
        out.append('}')
    out.append(r'\end{table}')
    return '\n'.join(out)


def main():
    md = open(MD).read()
    m_title = re.search(r'^# (.+)$', md, re.M)
    assert m_title, 'the manuscript must start with a level-1 heading carrying its title'
    preamble = PREAMBLE.replace('@@TITLE@@', inline(m_title.group(1).strip()))
    md = md[md.index('## Abstract'):]
    refs_md = md[md.index('## References'):]
    md = md[:md.index('## References')]

    body = [preamble]
    si_blocks = []
    in_si = False
    in_unnumbered = False
    fig_no = 0
    blocks = md.split('\n\n')
    i = 0
    while i < len(blocks):
        b = re.sub(r'^<!--.*?-->\s*', '', blocks[i].strip(), flags=re.S)
        i += 1
        if not b:
            continue
        if b.startswith('## Abstract'):
            continue
        if b.startswith('**Keywords:**'):
            body.append(r'\vspace{0.5em}' + '\n' +
                        inline(b.replace('**Keywords:**', '**Keywords.**')))
            continue
        if b == '---':
            continue
        if b.startswith('### '):
            t = re.sub(r'^###\s*(\d+\.\d+)?\s*', '', b)
            if in_si:
                si_blocks.append(r'\subsection*{' + inline(t) + '}')
            elif in_unnumbered:
                body.append(r'\subsection*{' + inline(t) + '}')
            else:
                body.append(r'\subsection{' + inline(t) + '}')
            continue
        if b.startswith('<!--'):
            continue
        if b.startswith(('## Supplemental', '## Supplementary')):
            in_si = True
            continue
        if b.startswith('## '):
            t = re.sub(r'^##\s*(\d+\.)?\s*', '', b)
            in_unnumbered = t in UNNUMBERED
            if in_unnumbered:
                body.append(r'\section*{' + t + '}')
            else:
                body.append(r'\section{' + inline(t) + '}')
            continue
        m = re.match(r'^\*\*Table (\w+)\.\*\*\s*(.*)$', b, re.S)
        if m:
            cap = m.group(2)
            tbl = blocks[i].strip(); i += 1
            (si_blocks if in_si else body).append(table_to_latex(tbl, 'tab:' + m.group(1), cap, m.group(1)))
            continue
        m = re.match(r'^\*\*Figure (\d)\.\*\*\s*(.*)$', b, re.S)
        if m:
            n = m.group(1)
            body.append('\n'.join([
                r'\begin{figure}[htbp]', r'\centering',
                r'\includegraphics[width=' + ('%g' % FIG_WIDTH[n] if n in FIG_WIDTH else '')
                + r'\textwidth]{figure' + n + '.png}',
                r'\caption{' + inline(m.group(2).replace('\n', ' ')) + '}',
                r'\label{fig:' + n + '}', r'\end{figure}']))
            fig_no += 1
            continue
        m = re.match(r'^(.*?)\s*\((\d)\)$', b.replace('\n', ' '))
        if m and m.group(2) in EQ and len(m.group(1)) < 400:
            body.append(r'\begin{equation}' + '\n' + EQ[m.group(2)] +
                        '\n' + r'\label{eq:' + m.group(2) + '}' + '\n' +
                        r'\end{equation}')
            continue
        (si_blocks if in_si else body).append(inline(b.replace('\n', ' ')))

    # Vancouver: bibliography ordered by first citation in the body, then in the SI
    text_so_far = '\n\n'.join(body + si_blocks)
    order = []
    for m in re.finditer(r'\\cite\{([^}]*)\}', text_so_far):
        for key in m.group(1).split(','):
            if key not in order:
                order.append(key)
    refs = {('r' + m.group(1)): m.group(2) for m in re.finditer(r'^(\d+)\.\s+(.*?)$', refs_md, re.M)}
    uncited = [k for k in refs if k not in order]
    body.append(r'\begin{thebibliography}{99}')
    for key in order + uncited:
        body.append(r'\bibitem{' + key + '} ' + inline(refs[key]))
    body.append(r'\end{thebibliography}')
    if si_blocks:
        body.append(r'\clearpage' + '\n' + r'\renewcommand{\thetable}{S\arabic{table}}' + '\n' + r'\setcounter{table}{0}' + '\n' + r'\section*{' + SI_TITLE + '}')
        body.extend(si_blocks)
    print('citation order:', [k[1:] for k in order], ' uncited:', [k[1:] for k in uncited])
    body.append(r'\end{document}')

    tex = '\n\n'.join(body)
    tex = re.sub(r'(?m)^\s*%.*$', '', tex)
    open(OUT, 'w').write(tex)
    print(f'wrote {OUT}  ({len(tex.splitlines())} lines, {fig_no} figures)')


if __name__ == '__main__':
    main()
