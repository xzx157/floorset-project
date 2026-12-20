"""Rebuild the timing chart and result tables from the three-round summary."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE.parent / 'model_test/report_a100/evidence/summary.json').read_text())
SERIES = [('forward', 'Forward', 'ink'), ('legalization', 'Legalize', 'teal'),
          ('geometry', 'Refine', 'amber!78'), ('rest', 'Search + other', 'ink!32')]


def time_figure():
    rows = [(name, stats) for name, stats in DATA['bands'].items() if name != '21-120']
    result = [r'\begin{tikzpicture}[x=1mm,y=1mm,every node/.style={font=\footnotesize\sffamily,text=ink}]']
    for i, (_, label, color) in enumerate(SERIES):
        x = [0, 16, 33, 47][i]
        result += [fr'\fill[{color}] ({x},36) rectangle ++(2.1,2.1);',
                   fr'\node[anchor=west,inner sep=0pt] at ({x+2.8},37) {{{label}}};']
    for x, label in [(12, 'Blocks'), (66, 'Time per 20 cases (s)'), (83,'Weight')]:
        result.append(fr'\node[anchor=east,font=\footnotesize\sffamily\bfseries] at ({x},31) {{{label}}};')
    scale = 42/max(sum(r['stages'].values()) for _,r in rows)
    for j, (key, row) in enumerate(rows):
        y = 25.5 - j*6.1
        stats = row['stages']
        total = sum(stats.values())
        result.append(fr"\node[anchor=east] at (12,{y}) {{{key.replace('-', '--')}}};")
        start = 13
        for name, _, color in SERIES:
            t = stats[name] if name != 'rest' else stats['exchange'] + stats['room'] + stats['other']
            width = scale*t
            result.append(fr'\fill[{color}] ({start:.3f},{y-1.7:.2f}) rectangle ++({width:.3f},3.4);')
            start += width
        result.append(fr'\node[anchor=east] at (66,{y:.2f}) {{{total:.2f}}};')
        result.append(fr"\node[anchor=east] at (83,{y:.2f}) {{{100*row['weight']:.2f}\%}};")
    result.append(r'\end{tikzpicture}')
    return result


def formal():
    lines = [r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}',
             r'\toprule',r'Start / order & $\cost$ & Zero soft violations & Solve (s) \\',r'\midrule']
    for key, name in [('laplacian','Laplacian / Q'), ('rule','Transformer / rule'),
                      ('v160',r'\textbf{Transformer / Q}')]:
        x = DATA['formal'][key]
        time = fr"{x['seconds']:.2f}\pm{x['sd']:.2f}"
        lines.append(fr"{name} & {x['local_cost']:.6f} & {x['clean']} & " + '$'+time+r'$ \\')
    return lines + [r'\bottomrule',r'\end{tabular*}']


def paired():
    lines = [r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}',
             r'\toprule',r'Output & $\cost$ & Wall & Group & MIB \\', r'\midrule']
    for key, label in [('legal','After legalization'), ('geometry','After geometric refinement'),
                       ('parent','After base search'), ('ordered','Parent + rule'), ('final','Parent + Q')]:
        if key == 'ordered':
            lines.append(r'\midrule')
        x = DATA['profiles'][key]
        lines.append(fr"{label} & {x['cost']:.6f} & " + ' & '.join(map(str,x['soft'])) + r' \\')
    return lines + [r'\bottomrule',r'\end{tabular*}']


if __name__ == '__main__':
    for name, maker in (('timing',time_figure), ('main-table',formal), ('paired-table',paired)):
        (HERE/(name+'.tex')).write_text('\n'.join(maker())+'\n', encoding='utf8',newline='\n')
