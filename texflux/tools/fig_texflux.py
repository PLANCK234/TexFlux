"""Paper figures from the result JSONs (shared style: tools/paperstyle.py).
  fig_budget         where the texture goes: per-band energy budget of the recursion (steady-state test, v1, a = 0.8)
  fig_theory_checks  (a) coherent gain, closed form vs measured  (b) incoherent energy kept: measured vs i.i.d. vs AR(1)
                     (c) transport error at fixed CFL
  fig_frontier       LPIPS / PSNR / E_temp against the RAFT warp error, all transports (independent-flow evaluation)
  fig_phase          local benefit criterion and fixed vs per-frequency weights (benefit test)
usage: fig_texflux.py RESULTS_DIR FIG_DIR [which ...]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paperstyle import (COH_KEPT, COH_LOST, FULL, INC_GONE, INC_KEPT, MUTED, NAME, PAL, plt,  # noqa: E402
                        save)

FREQ = 'frequency (cycles/pixel)'


def panel_title(ax, letter, text):
    ax.set_title(f'({letter}) {text}', loc='left', fontsize=7.5)


def fig_budget(res, out):
    d = json.loads((res / 'longseq' / 'E6.json').read_text())
    e = np.array(d['band_edges_cyc_per_px']); f = (e[:-1] + e[1:]) / 2
    v = d['results']['v1']; r = np.array(v['input']['inc_to_coh'])
    C, N = 1 / (1 + r), r / (1 + r)  # input energy per band normalised to 1
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.55), sharey=True, gridspec_kw={'wspace': 0.08})
    cols = [COH_KEPT, COH_LOST, INC_KEPT, INC_GONE]
    labels = ['coherent, kept', 'coherent, lost to transport', 'incoherent, kept (flicker)', 'incoherent, averaged away']
    for ax, s, letter in zip(axs, ('L', 'B', 'OGc'), 'abc'):
        row = v[f'{s}_a0.8']
        g2 = np.array([a ** 2 + b ** 2 for a, b in row['G_meas']])
        inc = np.array(row['inc_meas'])
        parts = [g2 * C, np.clip(1 - g2, 0, None) * C, inc * N, np.clip(1 - inc, 0, None) * N]
        ax.stackplot(f, *parts, colors=cols, labels=labels, linewidth=0)
        panel_title(ax, letter, NAME[s])
        ax.set_xlabel(FREQ); ax.set_xlim(f[0], f[-1]); ax.set_ylim(0, 1)
    axs[0].set_ylabel('share of input energy')
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='center left', bbox_to_anchor=(0.905, 0.55), handlelength=1.0, labelspacing=0.6)
    fig.subplots_adjust(right=0.9)
    save(fig, out, 'fig_budget')


def fig_theory_checks(res, out):
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.8), gridspec_kw={'wspace': 0.32})
    d = json.loads((res / 'longseq' / 'E6.json').read_text())
    e = np.array(d['band_edges_cyc_per_px']); f = (e[:-1] + e[1:]) / 2
    v = d['results']['v1']
    for s in ('L', 'C', 'B', 'OGc'):
        r = v[f'{s}_a0.8']
        gc, gm = np.array(r['G_closed']), np.array(r['G_meas'])
        axs[0].plot(f, np.hypot(gc[:, 0], gc[:, 1]), '-', color=PAL[s], label=NAME[s])
        axs[0].plot(f, np.hypot(gm[:, 0], gm[:, 1]), 'o', ms=3, mfc='white', mew=0.8, color=PAL[s])
    axs[0].axhline(1, color=MUTED, lw=0.5, ls=(0, (2, 2)))
    panel_title(axs[0], 'a', r'coherent gain $|R(\omega)|$, $a=0.8$'); axs[0].set_xlabel(FREQ)
    b = json.loads((res / 'longseq' / 'E6b_ar1.json').read_text())['results']['v1']
    for s in ('L', 'B'):
        r = b[f'{s}_a0.8']
        axs[1].plot(f, r['meas'], 'o', ms=3, mfc='white', mew=0.8, color=PAL[s])
        axs[1].plot(f, r['ar1'], '-', color=PAL[s])
        axs[1].plot(f, r['iid'], ':', color=PAL[s])
    axs[1].plot([], [], 'o', ms=3, mfc='white', mew=0.8, color=MUTED, label='measured')
    axs[1].plot([], [], '-', color=MUTED, label='AR(1) law')
    axs[1].plot([], [], ':', color=MUTED, label='i.i.d. law')
    axs[1].legend(loc='upper right')
    panel_title(axs[1], 'b', r'incoherent energy kept, $a=0.8$'); axs[1].set_xlabel(FREQ)
    c = json.loads((res / 'theory' / 'convergence_order.json').read_text())
    N = np.array(c['N'], float)
    for s_, k in (('C', 'cubic'), ('LZ', 'Lanczos-4'), ('L', 'bilinear'), ('MC', 'MacCormack + limiter'), ('B', 'BFECC bilinear + limiter')):
        axs[2].loglog(N, c['errors'][k], 'o-', ms=2.6, color=PAL[s_], label=NAME[s_])
    e1, e2 = c['errors']['bilinear'], c['errors']['BFECC bilinear + limiter']
    r1, r2 = 0.5 * e1[0] * N[0] / N, 0.4 * e2[0] * (N[0] / N) ** 2
    axs[2].loglog(N, r1, color=MUTED, lw=0.6, ls=(0, (3, 2))); axs[2].loglog(N, r2, color=MUTED, lw=0.6, ls=(0, (3, 2)))
    axs[2].text(N[-1] * 1.12, r1[-1], 'slope $-1$', fontsize=6, color=MUTED, va='center')
    axs[2].text(N[-1] * 1.12, r2[-1], 'slope $-2$', fontsize=6, color=MUTED, va='center')
    axs[2].set_xticks(N); axs[2].set_xticklabels([str(int(n)) for n in N]); axs[2].minorticks_off()
    axs[2].set_xlim(N[0] * 0.85, N[-1] * 2.4)
    panel_title(axs[2], 'c', 'transport error at fixed CFL'); axs[2].set_xlabel('grid size $N$')
    axs[2].set_ylim(5e-6, 1.2)
    hs = [plt.Line2D([], [], color=PAL[k], marker='o', ms=2.6, mfc='white', label=NAME[k]) for k in ('L', 'C', 'LZ', 'MC', 'B', 'OGc')]
    fig.legend(handles=hs, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.24), handlelength=1.6, columnspacing=1.4)
    save(fig, out, 'fig_theory_checks')


def fig_frontier(res, out):
    m = {}
    for p in sorted((res / 'indep').glob('rdgcvt_hard_*.json')):
        for k, v in json.loads(p.read_text())['methods'].items():
            m.setdefault(k, {}).update(v['per_clip'])

    def mean(k, key):
        return np.mean([c[key] for c in m[k].values()])
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.75), gridspec_kw={'wspace': 0.32})
    for ax, key, lab, letter in zip(axs, ('lpips', 'psnr', 'e_temporal'), (r'LPIPS $\downarrow$', r'PSNR (dB) $\uparrow$',
                                                                           r'$E_{\mathrm{temp}}$ (grey levels) $\downarrow$'), 'abc'):
        for s in ('L', 'B', 'LZ', 'MC', 'OGc'):
            xs = [mean(f'{s}{t}', 'warp_raft') for t in ('2', '4', '6', '8', '9')]
            ys = [mean(f'{s}{t}', key) for t in ('2', '4', '6', '8', '9')]
            ax.plot(xs, ys, 'o-', ms=2.4, color=PAL[s], label=NAME[s], lw=1.4 if s == 'B' else 1.0)
        ax.plot(mean('in', 'warp_raft'), mean('in', key), '*', ms=6, color=PAL['in'], label=NAME['in'])
        ax.set_xlabel(r'warp error, RAFT flow on GT $\downarrow$'); panel_title(ax, letter, lab)
    axs[0].legend(loc='upper right', fontsize=6)
    save(fig, out, 'fig_frontier')


def fig_phase(res, out):
    d = json.loads((res / 'longseq' / 'E8_benefit.json').read_text())
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.0), gridspec_kw={'width_ratios': [1.15, 1], 'wspace': 0.5})
    ax = axs[0]
    X = np.linspace(-0.02, 0.2, 400); Y = np.logspace(-4, 0, 300)
    XX, YY = np.meshgrid(X, Y)
    ax.contourf(XX, YY, (XX + YY > 0).astype(float), levels=[-0.5, 0.5, 1.5], colors=['#fbe3cf', '#dcefd8'])
    ax.plot(X, np.where(X < 0, -X, np.nan), color='#C8423A', lw=1.0)
    for vn, mk in (('v1', 'o'), ('v2', 's')):
        for b in d['results'][vn]['band'].values():
            x = (1 - b['h_mean']) * (b['beta_eff'] + b['b_sq_over_g']); y = max((1 - b['rho1']) * b['noise_to_signal'], 1.2e-4)
            sc = ax.scatter(x, y, c=[b['a_star_meas']], cmap='viridis', vmin=0, vmax=0.95, marker=mk, s=16,
                            edgecolors='k', linewidths=0.35, zorder=3)
    ax.set_yscale('log'); ax.set_xlim(-0.02, 0.2); ax.set_ylim(1e-4, 1)
    ax.set_xlabel(r'dissipation term $(1-h)\,\mathrm{Re}\langle b,g+b\rangle/|g|^2$')
    ax.set_ylabel(r'averaging term $(1-\rho)\sigma^2/|g|^2$')
    ax.text(0.12, 3e-4, 'filtering helps', fontsize=6.5, color='#1b6e3a', ha='center')
    ax.text(-0.011, 2.4e-4, 'hurts', fontsize=6.5, color='#9c3b14', ha='center')
    panel_title(ax, 'a', 'local criterion and measured bands')
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label(r'measured best $a$', fontsize=6.5)
    cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
    ax = axs[1]
    ag = np.array(d['a_grid'])
    for vn, col in (('v1', PAL['L']), ('v2', PAL['MC'])):
        r = d['results'][vn]
        ax.plot(ag, r['psnr_fixed_a'], '-', color=col, label=f'fixed $a$ (sequence {vn[1]})')
        ax.axhline(r['psnr_oracle_per_freq'], color=col, ls='--', lw=0.8)
        ax.axhline(r['psnr_plugin_per_freq'], color=col, ls=':', lw=0.8)
    ax.plot([], [], 'k--', lw=0.8, label=r'per-frequency, knows $g,b$')
    ax.plot([], [], 'k:', lw=0.8, label=r'per-frequency, observations only')
    ax.set_xlabel('filter weight $a$'); ax.set_ylabel('luma PSNR to ground truth (dB)')
    panel_title(ax, 'b', 'fixed vs. per-frequency weights'); ax.legend(loc='center', bbox_to_anchor=(0.56, 0.6), fontsize=6, ncol=2, columnspacing=1.0)
    save(fig, out, 'fig_phase')


def main():
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    which = sys.argv[3:] or ['budget', 'theory', 'frontier', 'phase']
    for k, fn in (('phase', fig_phase), ('budget', fig_budget), ('theory', fig_theory_checks), ('frontier', fig_frontier)):
        if k in which:
            fn(res, out)
    print('ok')


if __name__ == '__main__':
    main()
