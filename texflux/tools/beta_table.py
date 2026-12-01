"""LaTeX table of the real-video stable-hallucination analysis (results/indep/beta_real.json -> paper/beta_table.tex).
usage: beta_table.py BETA_JSON OUT_TEX"""
import json
import sys

NAMES = {'rdg': r'ours$^\dagger$', 'rrdb': 'R-ESRGAN ft', 'resrgan': 'R-ESRGAN'}
LO, HI = 3, 9  # bands (0.15, 0.20] and (0.45, 0.50] cycles/pixel


def main():
    d = json.load(open(sys.argv[1]))
    rows = []
    for key, s in d['summary'].items():
        g, lv = key.split('_')
        n = min(s['scenes_beta_below_-0.5'][LO:])
        p = s['persistence']
        rows.append(f"{NAMES[g]} & {lv} & ${s['beta_median'][LO]:.2f}$ & ${s['beta_median'][HI]:.2f}$ & {n}/{s['n_scenes']} & "
                    f"{s['kappa_median'][LO]:.2f} & {p['erased_mid']['pi_median']:.2f} & {p['erased_high']['pi_median']:.2f}\\\\")
    tex = r"""\begin{table}[t]\centering\small\setlength\tabcolsep{3pt}
\resizebox{\linewidth}{!}{\begin{tabular}{llcccccc}\toprule
& & \multicolumn{2}{c}{$\beta$ (median)} & & & \multicolumn{2}{c}{persistence $\pi$}\\\cmidrule(lr){3-4}\cmidrule(lr){7-8}
gen. & level & $.15$--$.2$ & $.45$--$.5$ & $\beta<-0.5$ & $\kappa$ & mid & high\\\midrule
""" + '\n'.join(rows) + r"""
\bottomrule\end{tabular}}
\caption{Stable hallucination on real video (60 validation-B scenes, output before our post-hoc filter, post hoc analysis). $\beta$: component of the error
along the truth per radial band (cycles/pixel); $\beta<-0.5$: scenes where this holds in every band above 0.15; $\kappa$: the
output's energy relative to the truth at 0.15--0.2; $\pi$: frame-to-frame correlation of the part orthogonal to the truth, warped
along ground-truth flow, relative to that of the true texture (mid 0.125--0.25, high 0.25--0.5). R-ESRGAN: official weights; ft: fine-tuned on our
degradations; $^\dagger$our pipeline, whose fusion step already contains a recursive filter ($a=0.5$).}\label{tab:beta}
\end{table}
"""
    open(sys.argv[2], 'w', newline='\n').write(tex)
    print(tex)


if __name__ == '__main__':
    main()
