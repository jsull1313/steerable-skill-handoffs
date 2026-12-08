"""Post-hoc mask ablation and a verified navigation witness figure."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from gymnasium.envs.toy_text.frozen_lake import FrozenLakeEnv

from run import BUDGETS, SIZE, TEST_BANKS, BankSearch, budget_curve

HERE = Path(__file__).resolve().parent


def ablate(task):
    total = np.zeros(len(BUDGETS))
    for b in range(TEST_BANKS):
        with np.load(HERE / f'{task}-bank-{b}.npz') as z:
            bank = BankSearch({k: z[k] for k in ('obs', 'actions', 'ends', 'labels')})
            bank.masks = []
            for r in range(SIZE):
                q = bank.query(r)
                order = q.rankings()['multiple_views']
                hit = z[f'r{r:02d}_outcomes'] == 1 - bank.data['labels'][r]
                costs = z[f'r{r:02d}_costs']
                total += budget_curve(order, hit, costs, bank.length[r])[0]
    return total.tolist()


def route_figure():
    case = next(row for row in json.loads((HERE / 'two-switch.json').read_text())
                if (row['bank'], row['recipient']) == (3, 1))
    with np.load(HERE / 'lake-bank-3.npz') as data:
        r = case['recipient']
        tapes = np.split(data['actions'].argmax(axis=1), data['ends'][1:-1])
        grid = data['grids'][r]
        middle = tapes[case['middle']][case['middle_from']:case['middle_until']]
        parts = [tapes[r][:case['recipient_cut']], middle, tapes[case['donor']][case['donor_cut']:]]
        assert data['labels'][r] == data['labels'][case['middle']] == 1
    env = FrozenLakeEnv(desc=grid, is_slippery=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 4.35))
    colors = ['#295580', '#bf6416', '#126c60']
    for ax, segments, title, expected in zip(axes, [[tapes[r]], parts],
                                             ['Recorded right exit', 'Verified left exit'], [5, 1], strict=True):
        cell, _ = env.reset(seed=1)
        ax.set_title(title, fontsize=14, pad=10)
        for y in range(7):
            for x in range(7):
                char = grid[y, x]
                fill = {b'H': '#a9afb7', b'G': '#dfede5'}.get(char, '#fbfbf9')
                ax.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor=fill,edgecolor='#d8d9d8',lw=.7))
        done = False
        for controls, color in zip(segments, colors):
            coords = [divmod(cell, 7)]
            for action in controls:
                cell, _, done, _, _ = env.step(action)
                coords.append(divmod(cell, 7))
                if done:
                    break
            y, x = np.array(coords).T
            ax.plot(x, y, color=color, lw=4, solid_capstyle='round')
            ax.scatter(x[0], y[0], s=44, color=color, edgecolor='white', zorder=4, linewidth=.9)
            if done:
                break
        assert done and cell == expected
        for label, x in [('L',1),('R',5)]:
            ax.text(x, 0, label, ha='center',va='center',fontsize=10,weight='bold',
                    bbox=dict(boxstyle='circle,pad=.22',fc='white',ec='#748479',lw=.7))
        ax.text(6,3.38,'Start',ha='center',fontsize=8)
        ax.set(xlim=(-.5,6.5),ylim=(6.5,-.5),aspect='equal')
        ax.axis('off')
    handles = [plt.Line2D([0], [0], color=color, lw=4, label=label)
               for color, label in zip(colors, ['Original prefix', 'Middle from right-exit demo',
                                                 'Suffix from left-exit demo'])]
    handles.append(Rectangle((0,0),1,1,facecolor='#a9afb7',label='Hole'))
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=10)
    fig.subplots_adjust(top=.89,bottom=.18,left=.04,right=.96,wspace=.16)
    fig.savefig(HERE / 'verified-route.png', dpi=175, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)
    env.close()


if __name__ == '__main__':
    report = {task: ablate(task) for task in ('claw', 'lake')}
    print(report)
    (HERE / 'unmasked.json').write_text(json.dumps(report, indent=2) + '\n')
    route_figure()
