"""TexFlux paper figures from the result JSONs.
  fig_budget         where the texture goes: per-band energy budget of the recursion (E6, v1, a = 0.8)
  fig_theory_checks  (a) coherent gain, closed form vs measured (E6)  (b) incoherent residual: measured vs i.i.d. vs AR(1) (E6b)
                     (c) empirical order of accuracy (E7)
  fig_frontier       LPIPS / PSNR / E_temporal against the RAFT warp error, dense a, all transports (independent evaluation)
usage: fig_texflux.py RESULTS_DIR FIG_DIR [which ...]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAL = {'L': '#0072B2', 'C': '#E69F00', 'B': '#009E73', 'BC': '#CC79A7', 'OGc': '#56B4E9', 'LZ': '#D55E00', 'LZl': '#F0A07A',
       'MC': '#000000', 'BA': '#7FBF9F', 'in': '#999999'}
NAME = {'L': 'bilinear', 'C': 'cubic (OpenCV)', 'B': 'BFECC (ours)', 'BC': 'BFECC cubic', 'OGc': 'OGWM (DGAF-VSR)',
        'LZ': 'Lanczos-4', 'LZl': 'Lanczos-4 + limiter', 'MC': 'MacCormack + limiter', 'BA': 'adaptive BFECC', 'in': 'no propagation'}
INK, MUTED = '#222222', '#777777'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 1.4,
                     'axes.grid': True, 'grid.color': '#e8e8e8', 'grid.linewidth': 0.6, 'font.family': 'DejaVu Sans'})


def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf'); fig.savefig(out / f'{name}.png', dpi=220); plt.close(fig)


def fig_budget(res, out):
    d = json.loads((res / 'longseq' / 'E6.json').read_text())
    e = np.array(d['band_edges_cyc_per_px']); f = (e[:-1] + e[1:]) / 2
    v = d['results']['v1']; r = np.array(v['input']['inc_to_coh'])
    C, N = 1 / (1 + r), r / (1 + r)  # input energy per band normalised to 1
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.3), sharey=True)
    cols = ['#0072B2', '#9ecae1', '#D55E00', '#fdd0a2']
    labels = ['coherent, kept', 'coherent, lost to transport', 'incoherent, kept (flicker)', 'incoherent, averaged away']
    for ax, s in zip(axs, ('L', 'B', 'OGc')):
        row = v[f'{s}_a0.8']
        g2 = np.array([a ** 2 + b ** 2 for a, b in row['G_meas']])
        inc = np.array(row['inc_meas'])
        parts = [g2 * C, np.clip(1 - g2, 0, None) * C, inc * N, np.clip(1 - inc, 0, None) * N]
        ax.stackplot(f, *parts, colors=cols, labels=labels, linewidth=0)
        ax.set_title(NAME[s], fontsize=8.5, fontweight='bold' if s == 'B' else 'normal')
        ax.set_xlabel('frequency (cycles/px)'); ax.set_xlim(f[0], f[-1]); ax.set_ylim(0, 1); ax.grid(False)
    axs[0].set_ylabel('share of input energy')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, out, 'fig_budget')


def fig_theory_checks(res, out):
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.35))
    d = json.loads((res / 'longseq' / 'E6.json').read_text())
    e = np.array(d['band_edges_cyc_per_px']); f = (e[:-1] + e[1:]) / 2
    v = d['results']['v1']
    for s in ('L', 'C', 'B', 'OGc'):
        r = v[f'{s}_a0.8']
        gc, gm = np.array(r['G_closed']), np.array(r['G_meas'])
        axs[0].plot(f, np.hypot(gc[:, 0], gc[:, 1]), '-', color=PAL[s], label=NAME[s])
        axs[0].plot(f, np.hypot(gm[:, 0], gm[:, 1]), 'o', ms=3, mfc='white', color=PAL[s])
    axs[0].axhline(1, color=MUTED, lw=0.7)
    axs[0].set_title('(a) coherent gain $|R(\\omega)|$, $a=0.8$', fontsize=8); axs[0].set_xlabel('frequency (cycles/px)')
    axs[0].legend(fontsize=6.3, loc='lower left')
    p = res / 'longseq' / 'E6b_ar1.json'
    if p.exists():
        b = json.loads(p.read_text())['results']['v1']
        for s in ('L', 'B'):
            r = b[f'{s}_a0.8']
            axs[1].plot(f, r['meas'], 'o', ms=3.2, mfc='white', color=PAL[s], label=f'{NAME[s]}: measured')
            axs[1].plot(f, r['ar1'], '-', color=PAL[s], label='AR(1) model' if s == 'L' else None)
            axs[1].plot(f, r['iid'], ':', color=PAL[s], label='i.i.d. model' if s == 'L' else None)
        axs[1].legend(fontsize=6.3, loc='upper right')
    axs[1].set_title('(b) incoherent energy kept, $a=0.8$', fontsize=8); axs[1].set_xlabel('frequency (cycles/px)')
    c = json.loads((res / 'theory' / 'convergence_order.json').read_text())
    N = np.array(c['N'], float)
    for s_, k in (('C', 'cubic'), ('LZ', 'Lanczos-4'), ('L', 'bilinear'), ('MC', 'MacCormack + limiter'), ('B', 'BFECC bilinear + limiter')):
        axs[2].loglog(N, c['errors'][k], 'o-', ms=3, color=PAL[s_], label=NAME[s_] if s_ != 'B' else 'BFECC + limiter (ours)')
    e1, e2 = c['errors']['bilinear'], c['errors']['BFECC bilinear + limiter']
    axs[2].loglog(N, 0.55 * e1[0] * N[0] / N, '--', color=MUTED, lw=0.8)
    axs[2].loglog(N, 0.45 * e2[0] * (N[0] / N) ** 2, '--', color=MUTED, lw=0.8)
    axs[2].text(N[3], 0.55 * e1[0] * N[0] / N[3] * 0.45, 'slope 1', fontsize=6.5, color=MUTED)
    axs[2].text(N[3], 0.45 * e2[0] * (N[0] / N[3]) ** 2 * 0.3, 'slope 2', fontsize=6.5, color=MUTED)
    axs[2].set_xticks(N); axs[2].set_xticklabels([str(int(n)) for n in N]); axs[2].minorticks_off()
    axs[2].set_title('(c) transport error vs grid size $N$', fontsize=8); axs[2].set_xlabel('grid size $N$ (CFL fixed)')
    axs[2].set_ylim(2e-7, 0.6); axs[2].legend(fontsize=5.8, loc='lower left')
    fig.tight_layout()
    save(fig, out, 'fig_theory_checks')


def fig_frontier(res, out):
    files = sorted((res / 'indep').glob('rdgcvt_hard_*.json'))
    if not files:
        return
    m = {}
    for p in files:
        for k, v in json.loads(p.read_text())['methods'].items():
            m.setdefault(k, {}).update(v['per_clip'])
    def mean(k, key):
        return np.mean([c[key] for c in m[k].values()])
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.4))
    for ax, key, lab in zip(axs, ('lpips', 'psnr', 'e_temporal'), ('LPIPS ↓', 'PSNR (dB) ↑', '$E_{temporal}$ ↓')):
        for s in ('L', 'B', 'LZ', 'MC', 'OGc'):
            xs = [mean(f'{s}{t}', 'warp_raft') for t in ('2', '4', '6', '8', '9')]
            ys = [mean(f'{s}{t}', key) for t in ('2', '4', '6', '8', '9')]
            ax.plot(xs, ys, 'o-', ms=2.8, color=PAL[s], label=NAME[s], lw=1.6 if s == 'B' else 1.1)
        ax.plot(mean('in', 'warp_raft'), mean('in', key), '*', ms=7, color=PAL['in'], label=NAME['in'])
        ax.set_xlabel('warp error, RAFT on GT ↓'); ax.set_title(lab, fontsize=8)
    axs[0].legend(fontsize=6.0, loc='upper right')
    fig.tight_layout()
    save(fig, out, 'fig_frontier')


def fig_phase(res, out):
    p = res / 'longseq' / 'E8_benefit.json'
    if not p.exists():
        return
    d = json.loads(p.read_text())
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.55), gridspec_kw={'width_ratios': [1.15, 1]})
    ax = axs[0]
    X = np.linspace(-0.02, 0.2, 400); Y = np.logspace(-4, 0, 300)
    XX, YY = np.meshgrid(X, Y)
    ax.contourf(XX, YY, (XX + YY > 0).astype(float), levels=[-0.5, 0.5, 1.5], colors=['#fdd0a2', '#c7e9c0'], alpha=0.9)
    ax.plot(X, np.where(X < 0, -X, np.nan), color='#D55E00', lw=1.2)
    for vn, mk in (('v1', 'o'), ('v2', 's')):
        for b in d['results'][vn]['band'].values():
            x = (1 - b['h_mean']) * (b['beta_eff'] + b['b_sq_over_g']); y = max((1 - b['rho1']) * b['noise_to_signal'], 1.2e-4)
            sc = ax.scatter(x, y, c=[b['a_star_meas']], cmap='viridis', vmin=0, vmax=0.95, marker=mk, s=22,
                            edgecolors='k', linewidths=0.4, zorder=3)
    ax.set_yscale('log'); ax.set_xlim(-0.02, 0.2); ax.set_ylim(1e-4, 1)
    ax.set_xlabel(r'dissipation term $(1-h)\,\mathrm{Re}\langle b,g+b\rangle/|g|^2$')
    ax.set_ylabel(r'averaging term $(1-\rho)\sigma^2/|g|^2$')
    ax.text(0.12, 3e-4, 'propagation helps', fontsize=7, color='#1b7837', ha='center')
    ax.text(-0.012, 2.5e-4, 'hurts', fontsize=7, color='#b35806', ha='center')
    ax.set_title('(a) small-$a$ benefit condition and E8 bands', fontsize=8); ax.grid(False)
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label('oracle $a^\star$', fontsize=7); cb.ax.tick_params(labelsize=6)
    ax = axs[1]
    ag = np.array(d['a_grid'])
    for vn, col in (('v1', PAL['L']), ('v2', PAL['MC'])):
        r = d['results'][vn]
        ax.plot(ag, r['psnr_fixed_a'], '-', color=col, label=f'fixed $a$ ({vn})')
        ax.axhline(r['psnr_oracle_per_freq'], color=col, ls='--', lw=1)
        ax.axhline(r['psnr_plugin_per_freq'], color=col, ls=':', lw=1)
    ax.plot([], [], 'k--', lw=1, label='oracle $a^\\star(\\omega)$ (uses $g,b$)')
    ax.plot([], [], 'k:', lw=1, label='plug-in $a(\\omega)$ (assumes $b=0$)')
    ax.set_xlabel('recursion weight $a$'); ax.set_ylabel('luma PSNR to ground truth (dB)')
    ax.set_title('(b) fidelity: fixed vs. per-frequency weights', fontsize=8); ax.legend(fontsize=6.2, loc='lower center')
    fig.tight_layout()
    save(fig, out, 'fig_phase')


def main():
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    which = sys.argv[3:] or ['budget', 'theory', 'frontier', 'phase']
    if 'phase' in which:
        fig_phase(res, out)
    if 'budget' in which:
        fig_budget(res, out)
    if 'theory' in which:
        fig_theory_checks(res, out)
    if 'frontier' in which:
        fig_frontier(res, out)
    print('ok')


if __name__ == '__main__':
    main()
