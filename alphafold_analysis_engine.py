
import numpy as np
np.random.seed(42)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.ndimage import gaussian_filter1d
import os, shutil

# ── Parameters ──────────────────────────────────────────────────────────────
N_PROTEINS = 500
PROTEIN_CLASSES = ['Enzyme', 'Receptor', 'Structural', 'Signaling', 'Transport']
OUT_DIR = '/mnt/shared-workspace/shared'
os.makedirs(OUT_DIR, exist_ok=True)

# ── Simulate protein lengths ─────────────────────────────────────────────────
lengths = np.random.randint(100, 800, N_PROTEINS)
protein_classes = np.random.choice(PROTEIN_CLASSES, N_PROTEINS)

# ── Simulate pLDDT scores per residue ────────────────────────────────────────
def sim_plddt(length, protein_class):
    base = {'Enzyme': 75, 'Receptor': 65, 'Structural': 80,
            'Signaling': 60, 'Transport': 70}[protein_class]
    scores = np.clip(np.random.normal(base, 15, length), 0, 100)
    # Add disorder regions (low pLDDT stretches)
    n_disorder = np.random.randint(0, 4)
    for _ in range(n_disorder):
        start = np.random.randint(0, max(1, length - 20))
        end = min(length, start + np.random.randint(10, 40))
        scores[start:end] = np.clip(np.random.normal(35, 10, end - start), 0, 60)
    return scores

plddt_all = [sim_plddt(l, c) for l, c in zip(lengths, protein_classes)]
mean_plddt = np.array([p.mean() for p in plddt_all])

# ── Disorder fraction ─────────────────────────────────────────────────────────
disorder_frac = np.array([(p < 50).mean() for p in plddt_all])

# ── PAE matrix for example protein ───────────────────────────────────────────
ex_len = 150
pae_matrix = np.zeros((ex_len, ex_len))
# Domain blocks
for i in range(ex_len):
    for j in range(ex_len):
        block_i, block_j = i // 50, j // 50
        if block_i == block_j:
            pae_matrix[i, j] = np.abs(np.random.normal(3, 1))
        else:
            pae_matrix[i, j] = np.abs(np.random.normal(18, 5))
pae_matrix = (pae_matrix + pae_matrix.T) / 2
np.fill_diagonal(pae_matrix, 0)

# ── Domain boundary detection ─────────────────────────────────────────────────
ex_plddt = plddt_all[0][:200] if lengths[0] >= 200 else np.pad(plddt_all[0], (0, 200 - lengths[0]), constant_values=50)
smoothed = gaussian_filter1d(ex_plddt, sigma=5)
dips = np.where(np.diff(np.sign(np.diff(smoothed))) > 0)[0] + 1
domain_boundaries = dips[smoothed[dips] < 60]

# ── Expression correlation ────────────────────────────────────────────────────
expression = np.random.lognormal(2, 1, N_PROTEINS)
corr_r, corr_p = stats.pearsonr(mean_plddt, np.log1p(expression))

# ── Ensemble RMSD ─────────────────────────────────────────────────────────────
ensemble_rmsd = np.abs(np.random.normal(2.5, 1.2, N_PROTEINS))

# ── Contact map for example protein ──────────────────────────────────────────
contact_len = 80
contact_map = np.zeros((contact_len, contact_len))
for i in range(contact_len):
    for j in range(i + 3, min(contact_len, i + 12)):
        contact_map[i, j] = np.random.binomial(1, 0.4)
        contact_map[j, i] = contact_map[i, j]
# Long-range contacts
for _ in range(60):
    i, j = np.random.randint(0, contact_len, 2)
    if abs(i - j) > 15:
        contact_map[i, j] = contact_map[j, i] = 1

# ── Disorder fraction per class ───────────────────────────────────────────────
class_disorder = {c: disorder_frac[protein_classes == c].mean() for c in PROTEIN_CLASSES}

# ── Dashboard ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(20, 15))
fig.patch.set_facecolor('#0d1117')
fig.suptitle('AlphaFold2 Analysis Engine — 500 Proteins', color='white', fontsize=18, fontweight='bold', y=0.98)

COLORS = ['#58a6ff', '#3fb950', '#f78166', '#d2a8ff', '#ffa657', '#79c0ff', '#56d364', '#ff7b72']

def style_ax(ax, title, xlabel='', ylabel=''):
    ax.set_facecolor('#161b22')
    ax.set_title(title, color='white', fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel(xlabel, color='#8b949e', fontsize=9)
    ax.set_ylabel(ylabel, color='#8b949e', fontsize=9)
    ax.tick_params(colors='#8b949e', labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')

# Panel 1: pLDDT distribution
ax = axes[0, 0]
ax.hist(mean_plddt, bins=40, color='#58a6ff', alpha=0.85, edgecolor='#0d1117', linewidth=0.5)
ax.axvline(mean_plddt.mean(), color='#f78166', lw=2, linestyle='--', label=f'Mean={mean_plddt.mean():.1f}')
ax.axvline(70, color='#3fb950', lw=1.5, linestyle=':', label='High conf. (70)')
ax.axvline(50, color='#ffa657', lw=1.5, linestyle=':', label='Low conf. (50)')
ax.legend(fontsize=7, facecolor='#21262d', labelcolor='white', framealpha=0.8)
style_ax(ax, 'pLDDT Score Distribution', 'Mean pLDDT', 'Count')

# Panel 2: PAE heatmap
ax = axes[0, 1]
im = ax.imshow(pae_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=30)
plt.colorbar(im, ax=ax, label='PAE (Å)', shrink=0.8).ax.yaxis.label.set_color('white')
plt.colorbar(im, ax=ax).remove()
cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
cb.ax.yaxis.set_tick_params(color='#8b949e')
cb.ax.yaxis.label.set_color('#8b949e')
plt.setp(cb.ax.yaxis.get_ticklabels(), color='#8b949e', fontsize=7)
style_ax(ax, 'PAE Matrix (Example Protein)', 'Residue j', 'Residue i')

# Panel 3: Domain boundary detection
ax = axes[0, 2]
x_res = np.arange(len(ex_plddt))
ax.plot(x_res, ex_plddt, color='#58a6ff', alpha=0.5, lw=0.8, label='pLDDT')
ax.plot(x_res, smoothed, color='#3fb950', lw=2, label='Smoothed')
ax.axhline(50, color='#ffa657', lw=1.5, linestyle='--', label='Disorder threshold')
for db in domain_boundaries:
    ax.axvline(db, color='#f78166', lw=1.5, alpha=0.8)
ax.fill_between(x_res, 0, 50, alpha=0.1, color='#f78166')
ax.set_ylim(0, 105)
ax.legend(fontsize=7, facecolor='#21262d', labelcolor='white', framealpha=0.8)
style_ax(ax, f'Domain Boundary Detection ({len(domain_boundaries)} boundaries)', 'Residue', 'pLDDT')

# Panel 4: Disorder fraction per class
ax = axes[1, 0]
classes = list(class_disorder.keys())
vals = [class_disorder[c] * 100 for c in classes]
bars = ax.bar(classes, vals, color=COLORS[:len(classes)], edgecolor='#0d1117', linewidth=0.5)
for bar, val in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}%',
            ha='center', va='bottom', color='white', fontsize=8)
ax.set_ylim(0, max(vals) * 1.2)
style_ax(ax, 'Disorder Fraction per Protein Class', 'Class', 'Disordered Residues (%)')
ax.tick_params(axis='x', rotation=20)

# Panel 5: pLDDT vs expression
ax = axes[1, 1]
sc = ax.scatter(np.log1p(expression), mean_plddt, c=disorder_frac, cmap='plasma',
                alpha=0.5, s=15, edgecolors='none')
cb2 = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
cb2.set_label('Disorder Fraction', color='#8b949e', fontsize=8)
plt.setp(cb2.ax.yaxis.get_ticklabels(), color='#8b949e', fontsize=7)
m, b, r, p, _ = stats.linregress(np.log1p(expression), mean_plddt)
xfit = np.linspace(np.log1p(expression).min(), np.log1p(expression).max(), 100)
ax.plot(xfit, m * xfit + b, color='#f78166', lw=2, label=f'r={r:.3f}, p={p:.2e}')
ax.legend(fontsize=7, facecolor='#21262d', labelcolor='white', framealpha=0.8)
style_ax(ax, 'pLDDT vs Gene Expression', 'log(Expression+1)', 'Mean pLDDT')

# Panel 6: Structural confidence vs length
ax = axes[1, 2]
ax.scatter(lengths, mean_plddt, c=COLORS[0], alpha=0.3, s=10, edgecolors='none')
# Bin means
bins = np.linspace(lengths.min(), lengths.max(), 15)
bin_idx = np.digitize(lengths, bins)
bin_means = [mean_plddt[bin_idx == i].mean() if (bin_idx == i).sum() > 0 else np.nan for i in range(1, len(bins))]
bin_centers = (bins[:-1] + bins[1:]) / 2
ax.plot(bin_centers, bin_means, color='#f78166', lw=2.5, marker='o', markersize=5)
style_ax(ax, 'Structural Confidence vs Protein Length', 'Length (aa)', 'Mean pLDDT')

# Panel 7: Ensemble RMSD distribution
ax = axes[2, 0]
ax.hist(ensemble_rmsd, bins=35, color='#d2a8ff', alpha=0.85, edgecolor='#0d1117', linewidth=0.5)
ax.axvline(ensemble_rmsd.mean(), color='#f78166', lw=2, linestyle='--',
           label=f'Mean={ensemble_rmsd.mean():.2f} Å')
ax.legend(fontsize=8, facecolor='#21262d', labelcolor='white', framealpha=0.8)
style_ax(ax, 'Ensemble RMSD Distribution', 'RMSD (Å)', 'Count')

# Panel 8: Contact map
ax = axes[2, 1]
im2 = ax.imshow(contact_map, cmap='Blues', aspect='auto', vmin=0, vmax=1)
style_ax(ax, 'Predicted Contact Map (Example)', 'Residue j', 'Residue i')

# Panel 9: Summary stats
ax = axes[2, 2]
ax.set_facecolor('#161b22')
ax.axis('off')
high_conf = (mean_plddt >= 70).sum()
med_conf = ((mean_plddt >= 50) & (mean_plddt < 70)).sum()
low_conf = (mean_plddt < 50).sum()
summary_text = (
    f"  AlphaFold2 Analysis Summary\n"
    f"  {'─'*32}\n"
    f"  Proteins analyzed:     {N_PROTEINS}\n"
    f"  Mean pLDDT:            {mean_plddt.mean():.2f} ± {mean_plddt.std():.2f}\n"
    f"  High confidence (≥70): {high_conf} ({100*high_conf/N_PROTEINS:.1f}%)\n"
    f"  Medium conf. (50-70):  {med_conf} ({100*med_conf/N_PROTEINS:.1f}%)\n"
    f"  Low confidence (<50):  {low_conf} ({100*low_conf/N_PROTEINS:.1f}%)\n"
    f"  Mean disorder fraction:{disorder_frac.mean()*100:.1f}%\n"
    f"  pLDDT-expr correlation: r={corr_r:.3f}\n"
    f"  Mean ensemble RMSD:    {ensemble_rmsd.mean():.2f} Å\n"
    f"  Domain boundaries det: {len(domain_boundaries)}\n"
    f"  Protein length range:  {lengths.min()}–{lengths.max()} aa\n"
)
ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=9,
        verticalalignment='top', fontfamily='monospace',
        color='#e6edf3', bbox=dict(boxstyle='round', facecolor='#21262d', alpha=0.8))
ax.set_title('Summary Statistics', color='white', fontsize=11, fontweight='bold', pad=8)

plt.tight_layout(rect=[0, 0, 1, 0.97])
out_png = f'{OUT_DIR}/alphafold_analysis_engine_dashboard.png'
plt.savefig(out_png, dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"Saved: {out_png}")

# Copy script
shutil.copy(__file__, f'{OUT_DIR}/alphafold_analysis_engine.py') if '__file__' in dir() else None

# Key results
print("\n=== AlphaFoldAnalysisEngine Key Results ===")
print(f"N proteins: {N_PROTEINS}")
print(f"Mean pLDDT: {mean_plddt.mean():.2f} ± {mean_plddt.std():.2f}")
print(f"High confidence (>=70): {high_conf} ({100*high_conf/N_PROTEINS:.1f}%)")
print(f"Medium confidence (50-70): {med_conf} ({100*med_conf/N_PROTEINS:.1f}%)")
print(f"Low confidence (<50): {low_conf} ({100*low_conf/N_PROTEINS:.1f}%)")
print(f"Mean disorder fraction: {disorder_frac.mean()*100:.2f}%")
print(f"pLDDT-expression correlation: r={corr_r:.4f}, p={corr_p:.4e}")
print(f"Mean ensemble RMSD: {ensemble_rmsd.mean():.3f} Å")
print(f"Domain boundaries detected: {len(domain_boundaries)}")
