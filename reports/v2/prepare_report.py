"""Stage saved evidence and figures; no training or test-set model selection."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
manifest = []
for directory in ('figures', 'evidence'):
    (HERE / directory).mkdir(exist_ok=True)

def stage(source, destination):
    source, destination = ROOT / source, HERE / destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    manifest.append({'source': source.relative_to(ROOT).as_posix(), 'local': destination.relative_to(HERE).as_posix(),
                     'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})

assets = {
    'reports/v1/figures/augmentation.png': 'noise.png',
    'results/ridge_other_dims/rmse_vs_D.png': 'ridge_bins.png',
    'results/ridge/cv_curves.png': 'ridge_cv.png',
    'mlp/bin_study_results/mlp_test_error_by_bin.png': 'mlp_bins.png',
    'reports/v1/figures/cnn_validation_summary.pdf': 'cnn_validation.pdf',
    'autoencoders/results/01_cv_normalized_mae_vs_dimension.pdf': 'autoencoder_cv.pdf',
    'autoencoders/results/18_selected_reconstructions_level3_D10.pdf': 'autoencoder_reconstruction.pdf',
    'compare_with_reference/figures/reference_training.pdf': 'reference_training.pdf',
    'compare_with_reference/figures/test_errors.pdf': 'reference_errors.pdf',
    'compare_with_reference/figures/test_predictions.pdf': 'reference_predictions.pdf',
    'cosmoreg_phase_randomization/runs/level3/model_16_5/figures/01_visual_and_spectrum_check.png': 'phase_visual.png',
}
for source, name in assets.items():
    stage(source, 'figures/' + name)
for source in ('results/ridge/ridge_results.csv', 'results/ridge_other_dims/ridge_other_dims_results.csv',
               'autoencoders/results/metrics.csv', 'autoencoders/results/README.md',
               'mlp/bin_study_results/summary.json', 'compare_with_reference/RESULTS.md',
               'compare_with_reference/REFERENCE.md', 'compare_with_reference/metrics.json',
               'cosmoreg_phase_randomization/runs/level3/model_16_5/summary.json',
               'reports/v1/tables/common_test.tex', 'reports/v1/tables/noise_test.tex'):
    stage(source, 'evidence/' + source)
for bins in (10, 30, 70, 90):
    for level in (1, 2, 3):
        source = f'mlp/bin_study_results/D={bins}/level{level}/test_results.json'
        stage(source, 'evidence/' + source)
for name in ('alen', 'danial'):
    for level in (1, 2, 3):
        source = f'results_level{level}_{name}.json'
        stage(source, 'evidence/' + source)
for level in (1, 2, 3):
    source = f'mlp/level{level}/level{level}_test_results.json'
    stage(source, 'evidence/' + source)
for source in ('config.yaml', 'camels_pipeline/splits.py', 'camels_pipeline/spectrum.py',
               'models/cnn10layer1.py', 'models/cnn16layer1.py', 'train_single.py',
               'final_train_cnn.py', 'autoencoders/model.py', 'autoencoders/experiment.py',
               'mlp/bin_study.py', 'augment/augmentation.py',
               'cosmoreg_phase_randomization/phase_randomization/transform.py',
               'cosmoreg_phase_randomization/phase_randomization/experiment.py'):
    stage(source, 'evidence/' + source)
for mode in ('original', 'log_field', 'delta_linear_orig', 'delta_linear'):
    for name in ('metrics.json', 'test_predictions.npy', 'test_labels.npy', 'test_simulation_ids.npy'):
        source = f'cosmoreg_phase_randomization/runs/level3/model_16_5/{mode}/{name}'
        stage(source, 'evidence/' + source)

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
def save(name):
    plt.savefig(HERE / 'figures' / name, bbox_inches='tight')
    plt.close()

# A schematic explains the actual radial averaging; it is not an experimental map.
fig, axes = plt.subplots(1, 2, figsize=(7, 2.7))
k = np.arange(-12, 13)
x, y = np.meshgrid(k, k)
r = np.hypot(x, y)
axes[0].imshow(((r >= 5) & (r < 6)).astype(float), origin='lower', extent=(-12.5,12.5,-12.5,12.5), cmap='Blues')
axes[0].set(xlabel=r'$k_x$ (mode index)', ylabel=r'$k_y$ (mode index)', title='One radial Fourier bin')
axes[1].axis('off')
axes[1].text(0, .8, 'Raw density map', fontsize=12)
axes[1].text(0, .55, r'$\delta=\rho/\bar\rho-1\ \longrightarrow\ {\rm FFT}_2(\delta)$', fontsize=12)
axes[1].text(0, .25, 'Squared amplitudes → radial mean\n→ log power → Ridge / MLP', fontsize=11)
save('power_pipeline.pdf')

names = ['Ridge', 'MLP', 'CNN-10\n(Danial)', 'CNN-16\n(Alen)', 'AE+Ridge\nCV-selected']
vals = np.array([[.0925,.1000],[.0896,.0973],[.0211,.0304],[.0192,.0324],[.1198111907,.1124162103]])
fig, ax = plt.subplots(figsize=(7, 3))
pos = np.arange(len(names))
ax.bar(pos-.18, vals[:,0], .36, label=r'$\Omega_m$')
ax.bar(pos+.18, vals[:,1], .36, label=r'$\sigma_8$')
ax.set(xticks=pos, xticklabels=names, ylabel='Per-map RMSE', title='Saved clean level-3 tests (1,800 maps / 120 simulations)')
ax.legend(ncol=2)
save('model_comparison.pdf')

summary = json.loads((ROOT/'cosmoreg_phase_randomization/runs/level3/model_16_5/summary.json').read_text())
modes = ['original','log_field','delta_linear_orig','delta_linear']
labels = ['Log original','Log randomized','Contrast original','Contrast randomized']
fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, unit in zip(axes, ('per_map', 'per_simulation')):
    for j, target in enumerate(('Omega_m', 'sigma_8')):
        values = [summary['modes'][m][unit][target]['rmse'] for m in modes]
        ax.bar(np.arange(4)+(j-.5)*.36, values, .36, label=('$\\Omega_m$' if j==0 else '$\\sigma_8$'))
    ax.set(xticks=np.arange(4), xticklabels=labels, title=unit.replace('_',' ').capitalize())
    ax.tick_params(axis='x', labelrotation=35)
axes[0].set_ylabel('RMSE (original target units)')
axes[1].legend()
save('phase_errors.pdf')

# Generated table of selected AE results, including both error measures.
rows = list(csv.DictReader((ROOT/'autoencoders/results/metrics.csv').open()))
lines = []
for row in rows:
    if row['selected_from_cv'] != 'True':
        continue
    lines.append(f"{row['level'][-1]} & {row['dimension']} & " + ' & '.join(f"{float(row[key]):.4f}" for key in (
        'test_Omega_m_mae','test_Omega_m_rmse','test_sigma_8_mae','test_sigma_8_rmse')) + r' \\')
(HERE/'ae_table.tex').write_text(
    r'\begin{tabular}{rrrrrr}\toprule'+'\n'+
    r'Level & $D$ & MAE $\Om$ & RMSE $\Om$ & MAE $\sig$ & RMSE $\sig$\\\midrule'+'\n'+
    '\n'.join(lines)+'\n'+r'\bottomrule\end{tabular}'+'\n')
(HERE/'source_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(f'Staged {len(manifest)} evidence files and generated three figures and one table.')
