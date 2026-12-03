"""LaTeX table of the real-video stable-hallucination measurement (results/indep/beta_real.json -> paper/beta_table.tex).
The JSON stores beta = gamma - 1; the paper reports gamma, the share of the true texture the output reproduces in a band.
usage: beta_table.py BETA_JSON OUT_TEX"""
import json
import sys

NAMES = {'rdg': r'ours, filtered$^\dagger$', 'rrdb': 'R-ESRGAN ft', 'resrgan': 'R-ESRGAN'}
LO, HI = 3, 9  # bands (0.15, 0.20] and (0.45, 0.50] cycles/pixel


def main():
    d = json.load(open(sys.argv[1]))
    rows = []
    # per-frame generators first; our pipeline, which already contains a recursive filter, last and separated
    order = ['resrgan_mild', 'resrgan_hard', 'rrdb_mild', 'rrdb_hard', None, 'rdg_mild', 'rdg_hard', 'rdg_unseen']
    for key in order:
        if key is None:
            rows.append(r'\midrule')
            continue
        s = d['summary'][key]
        g, lv = key.split('_')
        n = min(s['scenes_beta_below_-0.5'][LO:])  # beta < -0.5  <=>  gamma < 0.5
        p = s['persistence']
        rows.append(f"{NAMES[g]} & {lv} & {1 + s['beta_median'][LO]:.2f} & {1 + s['beta_median'][HI]:.2f} & {n}/{s['n_scenes']} & "
                    f"{s['kappa_median'][LO]:.2f} & {p['erased_mid']['pi_median']:.2f} & {p['erased_high']['pi_median']:.2f}\\\\")
    tex = r"""\begin{table}[t]\centering\small\setlength\tabcolsep{3pt}
\resizebox{\linewidth}{!}{\begin{tabular}{llcccccc}\toprule
& & \multicolumn{2}{c}{$\gamma$ (median)} & & & \multicolumn{2}{c}{persistence $\pi$}\\\cmidrule(lr){3-4}\cmidrule(lr){7-8}
gen. & level & $.15$--$.2$ & $.45$--$.5$ & $\gamma<0.5$ & $\kappa$ & mid & high\\\midrule
""" + '\n'.join(rows) + r"""
\bottomrule\end{tabular}}
\caption{Generated fine texture is almost unrelated to the truth, and only part of it persists. Main-validation scenes (60 per row),
output before any post-hoc filter. $\gamma$: share of the true texture the output reproduces per radial band (cycles/pixel; the
$4\times$ input's Nyquist frequency is 0.125); $\gamma<0.5$: scenes where this holds in every band above 0.15; $\kappa$: the output's
energy relative to the truth's at 0.15--0.2; $\pi$: frame-to-frame correlation of the part of the output unrelated to the truth,
along the true motion, relative to that of the true texture (mid 0.125--0.25, high 0.25--0.5). R-ESRGAN: official weights; ft:
fine-tuned on our degradations; $^\dagger$our pipeline, whose fusion step already contains a recursive filter ($a=0.5$).}\label{tab:gamma}
\end{table}
"""
    open(sys.argv[2], 'w', newline='\n').write(tex)
    print(tex)


if __name__ == '__main__':
    main()
