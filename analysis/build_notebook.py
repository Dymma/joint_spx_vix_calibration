# Builds analysis/panel_analysis.ipynb from source cells (run once, then execute
# the notebook with jupyter nbconvert).
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# Joint SPX/VIX calibration — 220-date panel analysis

Analysis of the recipe batch (`exps/batch_recipe/all_dates_augmented.csv`) feeding
Chapter 4, Section 4.5 of the dissertation:

* **Table 4.7** (`tab:panelacc`) — calibration accuracy per leg;
* **Table 4.8** (`tab:panelcons`) — the eq-(4.2) consistency estimators and the tilt cost;
* **Table 4.9** (`tab:panelregime`) — volatility-regime dependence of the SPX-$T_2$ residual;
* the regime scatter and estimator-distribution figures;
* supporting numbers for the prose (correlations, regression, the 2018-08-01 placement).

Panel: 220 eligible snapshots; **219 converge under the uniform recipe**. The single
exception (2020-08-19) diverges on the ±10% band (diagnosed joint wing arbitrage;
it converges on the ±5% body) and is excluded from the statistics below.""")

code("""import io, contextlib
import numpy as np
with contextlib.redirect_stderr(io.StringIO()):   # numexpr/bottleneck numpy-2 import noise
    import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

ROOT = Path('..')                       # repo root (notebook lives in analysis/)
CSV  = ROOT / 'exps/batch_recipe/all_dates_augmented.csv'
FIGS = ROOT / 'dissertation/figures'

T = pd.read_csv(CSV)
T['date'] = T['snapshot'].str[:10]
print(f'{len(T)} rows loaded')

EXCLUDED = ['2020-08-19']               # diverges on the 10% band (joint wing arbitrage)
C = T[~T.date.isin(EXCLUDED)].copy()
print(f'clean panel: n = {len(C)}  (excluded: {EXCLUDED})')""")

md("""## Sanity: convergence quality of the clean panel""")

code("""qual = pd.DataFrame({
    'martingale <= 1e-4':        [(C.max_mart <= 1e-4).sum()],
    'consistency <= 1e-4':       [(C.max_cons <= 1e-4).sum()],
    'consistency <= 1.3e-4':     [(C.max_cons <= 1.3e-4).sum()],
    'VIX legs within 0.05':      [(C.max_abs_CV <= 0.05).sum()],
    'n':                         [len(C)],
})
print(qual.T.to_string(header=False))
print()
print('dates with cons in (1e-4, 1.3e-4]:',
      C.loc[(C.max_cons > 1e-4) & (C.max_cons <= 1.3e-4), 'date'].tolist())""")

md("""## Table 4.7 — calibration accuracy (`tab:panelacc`)

Units follow the Nunes–Ruas–Dias convention: futures/forward relative errors and the
VIX-option IV MAPE in basis points, SPX option IV MAPEs in percent; the conditional
constraints as maximal absolute grid residuals.""")

code("""STATS = ['Mean', 'Median', 'Stdev', 'Min', 'P75', 'P95', 'P99', 'Max']
def stats8(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [x.mean(), np.median(x), x.std(ddof=1), x.min(),
            np.percentile(x, 75), np.percentile(x, 95), np.percentile(x, 99), x.max()]

rows47 = [
    ('VIX futures (rel. error, bp)',       C.relFV     * 1e4, '{:.1f}'),
    ('VIX options (IV MAPE, bp)',          C.ivmape_CV * 1e4, '{:.0f}'),
    ('SPX $T_1$ forward (rel. error, bp)', C.relF1     * 1e4, '{:.1f}'),
    ('SPX $T_1$ options (IV MAPE, \\\\%)',   C.ivmape_C1 * 100, '{:.2f}'),
    ('SPX $T_2$ options (IV MAPE, \\\\%)',   C.ivmape_C2 * 100, '{:.2f}'),
    ('Martingale (max abs.)',              C.max_mart,        '{:.1e}'),
    ('Consistency (max abs.)',             C.max_cons,        '{:.1e}'),
]
tab47 = pd.DataFrame([stats8(v) for _, v, _ in rows47],
                     index=[n for n, _, _ in rows47], columns=STATS)
display(tab47.round(4))

def latex_rows(rows):
    out = []
    for name, vals, fmt in rows:
        s = stats8(vals)
        cells = ' & '.join(fmt.format(v).replace('e-0', 'e-').replace('e+0', 'e+') for v in s)
        out.append(f'{name}  & {cells} \\\\\\\\')
    return '\\n'.join(out)

body47 = latex_rows(rows47)
print(body47)""")

md("""## Table 4.8 — consistency estimators and the tilt cost (`tab:panelcons`)

Three estimators of the *same* identity plus the price of enforcing it. The tilt
target shift is expressed in units of the SPX half-spread (0.25 index points).""")

code("""HALF_SPREAD = 0.25
rows48 = [
    ('Model-free estimate (\\\\%)',              C.mf_rel            * 100,  '{:+.1f}'),
    ('Finite estimate, liquid band (\\\\%)',     C.finite_rel_band   * 100,  '{:+.1f}'),
    ('Fitted-marginal estimate (\\\\%)',         C.fitted_rel_before * 100,  '{:+.1f}'),
    ('Tilt: max target shift (half-spreads)',  C.c2_shift_max / HALF_SPREAD, '{:.2f}'),
    ('Tilt: body deviation (\\\\%)',             C.tilt_body_dev     * 100,  '{:.2f}'),
]
tab48 = pd.DataFrame([stats8(v) for _, v, _ in rows48],
                     index=[n for n, _, _ in rows48], columns=STATS)
display(tab48.round(3))
body48 = latex_rows(rows48)
print(body48)""")

md("""## Table 4.9 — the regime law (`tab:panelregime`)""")

code("""edges  = [0, 15, 20, 30, np.inf]
labels = [r'$\\\\mathrm{VIX}\\\\leq 15$', r'$15<\\\\mathrm{VIX}\\\\leq 20$',
          r'$20<\\\\mathrm{VIX}\\\\leq 30$', r'$\\\\mathrm{VIX}>30$']
C['bucket'] = pd.cut(C.Fvix, edges, labels=labels)
tab49 = C.groupby('bucket', observed=True).agg(
    N          = ('Fvix', 'size'),
    MeanVIX    = ('Fvix', 'mean'),
    BridgeRange= ('bridge_reach', 'mean'),
    PV30       = ('PV30', 'mean'),
    PutResid   = ('t2_put_rel_mean', lambda x: 100*x.mean()),
    T2IVMAPE   = ('ivmape_C2', lambda x: 100*x.mean()),
)
display(tab49.round(4))

body49 = '\\n'.join(
    f'{i}  & {int(r.N)} & {r.MeanVIX:.1f} & {r.BridgeRange*100:.1f}\\\\% & '
    f'{r.PV30*100:.1f}\\\\% & {r.PutResid:+.2f} & {r.T2IVMAPE:.2f} \\\\\\\\'
    for i, r in tab49.iterrows())
print(body49)""")

md("""## The regime law: correlations and a two-variable regression

The thesis claim: the put-wing residual tracks the *reach* of the lognormal bridge
($F_V\\sqrt{\\delta}$), not the consistency gap. Skew is checked as a competing
explanation.""")

code("""y = C.t2_put_rel_mean * 100
corrs = {}
for v in ['bridge_reach', 'Fvix', 'PV30', 'iv_atm_T2', 'skew_T2', 'skew_T1', 'mf_rel']:
    m = C[[v]].join(y.rename('y')).dropna()
    corrs[v] = np.corrcoef(m[v], m.y)[0, 1]
    print(f'corr(put resid, {v:13s}) = {corrs[v]:+.3f}')
print(f\"corr(put resid, |mf_rel|    ) = {np.corrcoef(C.mf_rel.abs(), y)[0,1]:+.3f}\")

# OLS: putrel ~ bridge_reach + skew_T2 (numpy, plain t-stats)
m = C[['bridge_reach', 'skew_T2']].join(y.rename('y')).dropna()
X = np.column_stack([np.ones(len(m)), m.bridge_reach, m.skew_T2])
beta, *_ = np.linalg.lstsq(X, m.y.values, rcond=None)
res  = m.y.values - X @ beta
s2   = res @ res / (len(m) - X.shape[1])
se   = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
r2   = 1 - (res @ res) / ((m.y - m.y.mean()) @ (m.y - m.y.mean()))
print(f'\\nOLS putrel% ~ const + reach + skewT2   (n={len(m)}, R2={r2:.3f})')
for nm, b, s in zip(['const', 'bridge_reach', 'skew_T2'], beta, se):
    print(f'  {nm:13s} b={b:+9.3f}  se={s:.3f}  t={b/s:+6.2f}')""")

md("""## Where does 2018-08-01 (the reference's worked example) sit?""")

code("""r18 = C[C.date == '2018-08-01'].iloc[0]
print(f\"T2 IV MAPE     {r18.ivmape_C2*100:.2f}%   -> percentile {100*(C.ivmape_C2 < r18.ivmape_C2).mean():.1f}\")
print(f\"put residual  {r18.t2_put_rel_mean*100:+.2f}%   -> percentile {100*(C.t2_put_rel_mean < r18.t2_put_rel_mean).mean():.1f}\")
print(f\"VIX future     {r18.Fvix:.2f}     -> percentile {100*(C.Fvix < r18.Fvix).mean():.1f}\")
print(f\"skew T2        {r18.skew_T2:.2f}     -> percentile {100*(C.skew_T2 < r18.skew_T2).mean():.1f}\")
print(f\"bridge reach   {r18.bridge_reach*100:.2f}%    -> percentile {100*(C.bridge_reach < r18.bridge_reach).mean():.1f}\")""")

md("""## Figure: the regime scatter (thesis figure style)

Put-wing residual against the VIX level, all 219 dates, flagship dates annotated.
Thesis conventions: Times, navy data ink, no grid, ticks out, vector PDF.""")

code("""mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.linewidth': 0.6,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'pdf.fonttype': 42,
})
NAVY, GREY = (0.0, 0.20, 0.55), (0.55, 0.55, 0.55)

fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.axhline(0, color=GREY, lw=0.6, ls=':', zorder=1)
ax.scatter(C.Fvix, C.t2_put_rel_mean*100, s=14, color=NAVY, alpha=0.55,
           linewidths=0, zorder=2)

flags = {'2018-08-01': (8, 4), '2020-12-28': (10, 2), '2021-11-19': (-30, -16)}
for d, off in flags.items():
    rr = C[C.date == d].iloc[0]
    ax.scatter(rr.Fvix, rr.t2_put_rel_mean*100, s=46, facecolors='none',
               edgecolors='black', linewidths=0.9, zorder=3)
    ax.annotate(d, (rr.Fvix, rr.t2_put_rel_mean*100), textcoords='offset points',
                xytext=off, fontsize=8.5, color='black')

ax.set_xlabel(r'VIX futures level $F_V$ (volatility points)', fontsize=10)
ax.set_ylabel(r'SPX-$T_2$ put-wing residual (%)', fontsize=10)
ax.spines[['top', 'right']].set_visible(False)
ax.tick_params(labelsize=9)
fig.tight_layout()
fig.savefig(FIGS / 'fig_regime_scatter.pdf', bbox_inches='tight')
plt.show()""")

md("""## Figure: the three consistency estimators

Distribution of the eq-(4.2) relative error under the three estimators — the
model-free value is small; the finite (calibration-strike) value is a large,
systematically negative truncation artifact.""")

code("""data = [C.mf_rel*100, C.fitted_rel_before*100, C.finite_rel_band*100]
names = ['Model-free', 'Fitted marginals\\n(pre-tilt)', 'Finite, liquid band']

fig, ax = plt.subplots(figsize=(6.2, 2.9))
ax.axvline(0, color=GREY, lw=0.6, ls=':', zorder=1)
bp = ax.boxplot(data, vert=False, widths=0.5, tick_labels=names,
                showfliers=True, patch_artist=True,
                flierprops=dict(marker='o', markersize=2.5,
                                markerfacecolor=NAVY, markeredgecolor='none', alpha=0.5),
                medianprops=dict(color='black', lw=1.1),
                boxprops=dict(facecolor=(0.0, 0.20, 0.55, 0.15), edgecolor=NAVY, lw=0.9),
                whiskerprops=dict(color=NAVY, lw=0.9),
                capprops=dict(color=NAVY, lw=0.9))
ax.set_xlabel('Consistency identity, relative error (%)', fontsize=10)
ax.invert_yaxis()
ax.spines[['top', 'right']].set_visible(False)
ax.tick_params(labelsize=9)
fig.tight_layout()
fig.savefig(FIGS / 'fig_estimators.pdf', bbox_inches='tight')
plt.show()""")

md("""## Export: LaTeX table bodies

Written to `analysis/panel_tables.tex` for insertion into `dissertation/main.tex`.""")

code("""out = Path('panel_tables.tex')
out.write_text(
    '%% ---- tab:panelacc body ----\\n'  + body47 +
    '\\n\\n%% ---- tab:panelcons body ----\\n' + body48 +
    '\\n\\n%% ---- tab:panelregime body ----\\n' + body49 + '\\n')
print(out.read_text())""")

nb['cells'] = cells
nbf.write(nb, 'panel_analysis.ipynb')
print('notebook written')
