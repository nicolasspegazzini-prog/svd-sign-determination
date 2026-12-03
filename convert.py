"""Markdown -> LaTeX conversion for the arXiv submission.

Explicit rather than clever. Two constructs are genuinely ambiguous and both are
handled by stated rules with tests rather than by inference:

  <sup>..</sup>  is used in the source for BOTH citations and exponents.
                 Resolving it wrongly silently invents or destroys references.
  greek/symbols  must render as \nu inside math and $\nu$ outside it.

Special characters are therefore reduced to markers first, the document
structure is built, and the markers are expanded last by a pass that tracks
whether it is inside math mode.
"""
import re

GREEK = {'ν': 'nu', 'μ': 'mu', 'π': 'pi', 'σ': 'sigma', 'θ': 'theta',
         'Σ': 'Sigma', 'Δ': 'Delta', 'γ': 'gamma', 'λ': 'lambda', 'β': 'beta', 'τ': 'tau'}
SYM = {'≥': 'geq', '≤': 'leq', '×': 'times', '≈': 'approx', '∈': 'in',
       '√': 'surd', '±': 'pm', '·': 'cdot', '∼': 'sim', '→': 'rightarrow'}
BARE = {'ℝ': r'\mathbb{R}', '‖': r'\|'}
MARK = re.compile(r'@@([A-Za-z]+[0-9X]*)@@')
# The symbol that carries a script: a marker, or ONE letter standing alone. The
# last letter of a word is not a symbol: "cm<sup>-1</sup>" and "Var<sub>i</sub>"
# keep the word upright and attach the script to it.
PULLABLE = re.compile(r'(@@[A-Za-z]+[0-9X]*@@|(?<![A-Za-z])[A-Za-z])$')


def _tokenise(s):
    s = s.replace('x\u0304', '@@barx@@').replace('\u03c3\u0302', '@@hatsigma@@')
    s = s.replace('≠', '@@neq@@').replace('≪', '@@ll@@')
    s = s.replace('\u2261', '@@equiv@@')
    for ch, name in GREEK.items():
        s = s.replace(ch, f'@@{name}@@')
    for ch, name in SYM.items():
        s = s.replace(ch, f'@@{name}@@')
    s = s.replace('ℝ', '@@RR@@').replace('‖', '@@NORM@@')
    s = s.replace('−', '@@MINUS@@')
    return s


def _sup_is_citation(before, body, last_was_script):
    """
    A citation is a bare number list that FOLLOWS PROSE. Everything else is an
    exponent. The last condition matters: a superscript after a closing norm
    bar or brace is mathematics, and misreading it invents a reference that
    compiles silently.
    """
    if last_was_script:                      # s_1^2 -> exponent
        return False
    if not re.fullmatch(r'[\d,]+', body):    # T, r, n x m, -6 -> exponent
        return False
    if before[-1:].isdigit():                # 2^r, 10^6 -> exponent
        return False
    if not re.search(r'[A-Za-z.,;:)\]]$', before):   # ||...||^2 -> exponent
        return False
    if before.endswith(')') and _paren_group_is_math(before):
        return False                         # (x_{j+1} - x_j)^2 -> exponent
    return True                              # previously.^14 -> citation


def _paren_group_is_math(before):
    """
    `before` ends with ')'. Walk back to the matching '(' and report whether
    the group contains mathematics: a '$' emitted for an earlier script, or a
    '@@' marker for a Greek letter, operator or bare symbol. A prose group
    such as '(Table 1)' contains neither, and a superscript after it remains
    a citation. An unmatched ')' is treated as prose.
    """
    depth = 0
    for i in range(len(before) - 1, -1, -1):
        c = before[i]
        if c == ')':
            depth += 1
        elif c == '(':
            depth -= 1
            if depth == 0:
                group = before[i + 1:-1]
                return ('$' in group) or ('@@' in group)
    return False


def _subsup(s):
    out, i, last_was_script = [], 0, False
    tok = re.compile(r'<(sub|sup)>(.*?)</\1>')
    while i < len(s):
        m = tok.search(s, i)
        if not m:
            out.append(s[i:]); break
        out.append(s[i:m.start()])
        if s[i:m.start()].strip():
            last_was_script = False
        before = ''.join(out)
        kind, body = m.group(1), m.group(2)
        if kind == 'sup' and _sup_is_citation(before, body, last_was_script):
            out.append('@@CITE' + body.replace(',', 'X') + '@@')
            last_was_script = False
        else:
            op = '_' if kind == 'sub' else '^'
            if kind == 'sub' and re.fullmatch(r'rec|L|R|MP|D|M|2,D|2,M', body):
                body = r'\mathrm{' + body + '}'
            mm = PULLABLE.search(before) if not before.endswith('$') else None
            if mm:
                out[-1] = out[-1][:len(out[-1]) - len(mm.group(1))]
                out.append('$' + mm.group(1) + op + '{' + body + '}$')
            else:
                out.append('$' + op + '{' + body + '}$')
            last_was_script = True
        i = m.end()
    return ''.join(out)


def _expand(s):
    """Expand markers, emitting math-mode or text-mode forms as appropriate."""
    parts = s.split('$')
    for k, seg in enumerate(parts):
        in_math = (k % 2 == 1)
        def sub(m):
            name = m.group(1)
            if name.startswith('CITE'):
                nums = name[4:].split('X')
                return r'\cite{' + ','.join('r' + n for n in nums) + '}'
            if name == 'RR':
                body = r'\mathbb{R}'
            elif name == 'NORM':
                body = r'\|'
            elif name == 'MINUS':
                body = '-'
            elif name == 'barx':
                body = r'\bar{x}'
            elif name == 'hatsigma':
                body = r'\hat{\sigma}'
            elif name in ('neq', 'll', 'equiv'):
                body = '\\' + name + ' '
            elif name.startswith('MATRIX'):
                body = r'\mathbf{' + name[6:] + '}'
            elif name in GREEK.values() or name in SYM.values():
                body = '\\' + name + ' '        # trailing space: \timesm is not \times m
            else:
                return m.group(0)
            return body if in_math else '$' + body.rstrip() + '$'
        parts[k] = MARK.sub(sub, seg)
    return '$'.join(parts)


def inline(s):
    codes = []
    def stash(m):
        codes.append(m.group(1)); return f"@@CODE{len(codes)-1}@@"
    s = re.sub(r'`([^`]+)`', stash, s)
    urls = []
    def stash_url(m):
        u = m.group(0)
        tail = ""
        while u and u[-1] in ".,;:":              # sentence punctuation is not part of a URL
            tail = u[-1] + tail; u = u[:-1]
        urls.append(u); return f"@@URL{len(urls)-1}@@" + tail
    s = re.sub(r'https?://[^\s<>()\[\]]+', stash_url, s)   # verbatim, typeset with \url
    s = _tokenise(s)
    s = re.sub(r'\*\*([A-Za-z]{1,4})\*\*', r'@@MATRIX\1@@', s)
    s = _subsup(s)
    s = re.sub(r'\*\*([^*]+)\*\*', r'\\textbf{\1}', s)
    s = re.sub(r'(?<!\*)\*([^*\n]+)\*(?!\*)', r'\\emph{\1}', s)
    s = s.replace('—', '---').replace('–', '--')
    s = s.replace('…', r'\ldots')
    s = s.replace('“', '``').replace('”', "''").replace('’', "'")
    s = re.sub(r'(?<!\\)%', r'\\%', s)
    s = re.sub(r'(?<!\\)&', r'\\&', s)
    s = re.sub(r'(?<!\\)_(?![{^])', r'\\_', s)
    s = s.replace('$$', '')
    for _ in range(10):
        t = re.sub(r'\$([^$]*)\$\$([^$]*)\$', r'$\1\2$', s)
        if t == s: break
        s = t
    s = _expand(s)
    s = s.replace('$$', '')
    for _ in range(10):                      # collapse again: expansion creates new pairs
        t = re.sub(r'\$([^$]*)\$\$([^$]*)\$', r'$\1\2$', s)
        if t == s: break
        s = t
    s = re.sub(r'\s+\$', ' $', s)
    for i, c in enumerate(codes):
        s = s.replace(f"@@CODE{i}@@", r'\texttt{' + c.replace('_', r'\_') + '}')
    for i, u in enumerate(urls):
        s = s.replace(f"@@URL{i}@@", r'\url{' + u + '}')
    return s
