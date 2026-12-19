"""Regenerates every number and data figure of the thesis from the logs, the notebooks and the models, in one command.

    python reproduce.py            # all steps; the stress test is redrawn from its saved CSV (seconds)
    python reproduce.py --full     # also recomputes the stress test from the camera frames (about 170 000 images, minutes)

Steps, in order (each one is a script of this folder, see thesis/VERIFY.md):
  statistics of the paired comparisons, camera figures, stress test, baseline vs shadow-trained, pre-processing steps,
  new camera session of the shadow-trained model, real digits vs MNIST, training on the board, then the didactic figures
  in thesis/figures and the copy of the two stress-test figures into the thesis.
Without the thesis repository next to this one, every number is still regenerated and the data figures go to
Training/results/figures; only the didactic figures of the thesis are skipped.
Requirements: Python 3.10+, numpy, matplotlib, onnx, onnxruntime (Training/requirements.txt).
Text outputs (.md, .csv, and the printed output of each step in ../results/reproduce/) are compared with the previous run:
the script ends by listing what changed. Nothing changed = every number of the thesis is reproduced."""
import hashlib, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
THESIS = TRAINING.parent.parent / 'thesis'
RESULTS = TRAINING / 'results'
OUT = RESULTS / 'reproduce'
FULL = '--full' in sys.argv
PY = sys.executable

STEPS = [  # (name, script and arguments)
    ('statistics', ['thesis_statistics.py']),
    ('camera_figures', ['camera_figures.py']),
    ('stress_test', ['stress_test.py'] + ([] if FULL else ['--figure-only'])),
    ('stress_test_shadow_trained', ['stress_test.py', '--model', str(TRAINING / 'models/shadow_trained/model_int8.onnx'),
                                    '--tag', 'shadow_trained'] + ([] if FULL else ['--figure-only'])),
    ('compare_stress_test', ['compare_stress_test.py', 'shadow_trained']),
    ('preprocess_steps', ['preprocess_steps.py']),
    ('board_test_ceiling', ['board_test.py', '2026-12-11_B3_2_ceiling.log', '--cut-label', '1']),
    ('board_test_shadow', ['board_test.py', '2026-12-11_B3_3_shadow.log']),
    ('digit_stats', ['digit_stats.py']),
    ('board_training', ['b4_board_results.py']),
]
COPIES = [(RESULTS / 'shadow_stress_test/stress_curves_baseline.png', THESIS / 'figures/shadow_stress.png'),
          (RESULTS / 'shadow_training/compare_baseline_vs_shadow_trained.png', THESIS / 'figures/shadow_training_stress.png')]


def text_outputs():
    files = [f for f in RESULTS.rglob('*') if f.suffix in ('.md', '.csv', '.txt') and f.name != 'README.md']
    files += list((TRAINING / 'models').rglob('*.csv'))
    return {f: hashlib.md5(f.read_bytes()).hexdigest() for f in files}


def run(name, cmd, cwd):
    print(f'-> {name}: {" ".join(cmd)}', flush=True)
    r = subprocess.run([PY] + cmd, cwd=cwd, capture_output=True, text=True)
    root = str(TRAINING.parent.parent)                 # machine-specific paths would make every run look different
    text = r.stdout.replace(root, '<root>').replace(root.replace('\\', '/'), '<root>')
    (OUT / f'{name}.txt').write_text(text, encoding='utf-8')
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:]); sys.exit(f'step {name} failed')


OUT.mkdir(exist_ok=True)
before = text_outputs()
for name, cmd in STEPS:
    run(name, cmd, HERE)
if THESIS.is_dir():          # the thesis repository next to this one: also its figures
    for src, dst in COPIES:
        shutil.copyfile(src, dst)
    for fig in sorted((THESIS / 'figures').glob('*.py')):
        run('figure_' + fig.stem, [fig.name], fig.parent)
else:
    print('Thesis repository not found next to this one: data figures written to Training/results/figures, '
          'didactic figures of the thesis skipped.')
after = text_outputs()

changed = sorted(str(f.relative_to(TRAINING)) for f in after if f in before and after[f] != before[f])
new = sorted(str(f.relative_to(TRAINING)) for f in after if f not in before)
print('\nDone. Printed output of every step in', OUT.relative_to(TRAINING))
if changed:
    print('Changed since the previous run:', *changed, sep='\n  ')
if new:
    print('New files (no previous run to compare with):', *new, sep='\n  ')
if not changed:
    print('No text output changed: every number is reproduced.')
