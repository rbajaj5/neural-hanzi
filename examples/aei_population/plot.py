"""Draw aggregate adoption paths and the three persistence measures from saved runs."""
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent / 'results'
with gzip.open(root/'paths.csv.gz', 'rt') as f:
    paths = list(csv.DictReader(f))
with (root/'summary.csv').open() as f:
    summaries = {(r['scenario'], r['policy']): r for r in csv.DictReader(f)
                 if r['horizon'] == '4000'}

ink, grey, grid = '#152b3e', '#445f71', '#d9e1e6'
colors = {'J': '#b0441b', 'C': '#5d659a', 'H': '#087966'}
labels = {'J': 'Juche (local)', 'C': 'Receipt only', 'H': 'Hybrid'}
plt.rcParams.update({'font.size': 12, 'text.color': ink, 'axes.labelcolor': grey,
                     'xtick.color': grey, 'ytick.color': grey, 'font.family':'DejaVu Sans'})
fig = plt.figure(figsize=(12, 8), facecolor='white')
fig.text(.07, .936, 'When does local sensing take over?', fontsize=24, weight='bold')
fig.text(.07, .887, 'Mean share across 128 populations of 240 robots. Each robot has a 0.2% chance of redrawing its policy per round.',
         fontsize=11.5, color=grey)
for i, (scenario, title) in enumerate([('baseline', '0.10% false alarms per check'),
                                       ('accurate', '0.01% false alarms per check')]):
    ax = fig.add_axes([.082 + .485*i, .465, .388, .283])
    for p in ('C', 'H', 'J'):
        pts = [r for r in paths if r['scenario'] == scenario and r['policy'] == p
               and int(r['round']) <= 500]
        ax.plot([int(r['round']) for r in pts], [float(r['mean']) for r in pts],
                color=colors[p], lw=2.9, label=labels[p],
                ls={'J':'-', 'H':(0,(5,1)), 'C':(0,(1.3,1.2))}[p])
    ax.set_title(title, loc='left', fontweight='bold', color=ink, fontsize=14, pad=12)
    ax.set(xlim=(0,500), ylim=(0,1), xticks=range(0,501,100), yticks=[0,.25,.5,.75,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=grid)
    ax.set_xlabel('Round', labelpad=7, fontsize=11)
    if i == 0:
        lines, names = ax.get_legend_handles_labels()
        fig.legend(lines[::-1], names[::-1], loc='center left', bbox_to_anchor=(.059,.84),
                   ncol=3, frameon=False, handlelength=2.4, columnspacing=2.2)
fig.text(.07, .322, 'Juche persistence in rounds 3,901–4,000', fontsize=16, weight='bold')
for x, title in zip([.07, .48, .65, .85], ['False alarms', 'Robots', 'Teams', 'Populations']):
    fig.text(x, .271, title, fontsize=12, color=grey, weight='bold',
             ha='left' if x == .07 else 'center')
for i, (sc, label) in enumerate([('baseline','0.10% per check'), ('accurate','0.01% per check')]):
    y = .215 - i * .06
    fig.add_artist(plt.Line2D([.07, .945], [y+.037, y+.037], color=grid, lw=1))
    r = summaries[sc,'J']
    values = [label, f"{float(r['micro']):.1%}", f"{float(r['meso']):.1%}",
              f"{r['dominant']} / {r['runs']}"]
    for j, (x, value) in enumerate(zip([.07,.48,.65,.85], values)):
        fig.text(x, y, value, fontsize=14, color=ink if j==0 else colors['J'],
                 weight='normal' if j==0 else 'bold', ha='left' if j==0 else 'center')
fig.text(.07,.084,'Each round in the window must qualify. A robot must keep using Juche, a team must have at least 13 of 16 using it,',
         color=grey, fontsize=11)
fig.text(.07,.05,'and a population must have at least 90% using it. Each panel shows the first 500 rounds of the longer run.',
         color=grey, fontsize=11)
fig.savefig(root/'adoption.png', dpi=150, metadata={'Software':'Matplotlib'})
