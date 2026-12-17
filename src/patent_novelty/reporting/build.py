"""Rebuild the report from saved results; never train models or fetch data."""
import argparse
import csv
import os
import shutil
import subprocess
import sys

from patent_novelty.config import ROOT
KEYS = [('pre', 'y102'), ('pre', 'y103'), ('post', 'y102'), ('post', 'y103')]
CLASSIC = 'results_controls_claims_basic_familiarity_foster_new_words.csv'
ROWS = [
    ('Basic predictors', None, None, None),
    ('Constant score', 'results_controls_claims_basic.csv', 'model', 'majority'),
    ('Controls', 'results_controls_claims_basic.csv', 'model', 'controls'),
    ('Controls + claim statistics', 'results_controls_claims_basic.csv', 'model', 'controls + claims_basic'),
    ('Literature measures with controls', None, None, None),
    ('Familiarity', CLASSIC, 'model', 'controls + familiarity'),
    ('Foster measures', CLASSIC, 'model', 'controls + foster'),
    ('New-word counts', CLASSIC, 'model', 'controls + new_words'),
    ('All measures + claim statistics', CLASSIC, 'model', 'controls + all features'),
    ('Application text and retrieved evidence', None, None, None),
    ('Title/abstract embedding MLP', 'results_patentsberta_tuned.csv', 'features', 'controls_claims_embeddings'),
    ('Claims-text ensemble', 'results_additional_summary.csv', 'role', 'claims_text'),
    ('+ validation-selected context', 'results_additional_summary.csv', 'role', 'validation_selected'),
    ('Examiner-conditioned predictors', None, None, None),
    ('Controls + claims + examiner (LR)', 'results_examiner.csv', 'model', 'controls + claims + examiner'),
    ('Controls + claims + examiner (MLP)', 'results_neural.csv', 'model', 'neural network (64,)'),
]


def result_table():
    body, evidence = [], []
    for label, filename, column, value in ROWS:
        if filename is None:
            if body:
                body.append(r'\midrule')
            body.append(r'\multicolumn{5}{l}{\textit{' + label + r'}} \\')
            continue
        path = ROOT / 'results' / filename
        if not path.exists() and filename != CLASSIC:
            raise FileNotFoundError(path)
        rows = list(csv.DictReader(path.open())) if path.exists() else []
        cells = []
        for block, target in KEYS:
            matches = [r for r in rows if (r.get('block'), r.get('target'), r.get(column)) == (block, target, value)]
            if len(matches) != 1 and path.exists():
                raise ValueError(f'{filename}: expected one {value}/{block}/{target} row, got {len(matches)}')
            r = matches[0] if matches else {}
            auc = r.get('test_auc', '')
            cells.append(f'{float(auc):.3f}' if auc else r'\pending')
            evidence.append(dict(label=label, block=block, target=target, test_auc=auc,
                                 source_csv=filename, selector_column=column, selector_value=value,
                                 n_test=r.get('n_test', ''), status='available' if auc else 'pending'))
        body.append(label + ' & ' + ' & '.join(cells) + r' \\')
    lines = [r'\begin{table*}[t]', r'\centering\small',
             r'\caption{Test ROC-AUC on the held-out test period (pre-AIA: 2012--15 March 2013; post-AIA: 2016). Literature rows include controls; the combined row also adds claim statistics. Text models include controls and claim statistics. Examiner rows use controls, claim statistics and examiner strictness, but no text. The text-model test cohorts (66,720 / 58,382) are slightly smaller than the baseline cohorts (66,803 / 58,522), so differences across groups are descriptive. Baseline 95\% bootstrap intervals are about $\pm$0.004.}',
             r'\label{tab:report}', r'\begin{tabular}{lcccc}', r'\toprule',
             r'Model & Pre-AIA \S102 & Pre-AIA \S103 & Post-AIA \S102 & Post-AIA \S103 \\',
             r'\midrule', *body, r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    (ROOT / 'report/tables/report_results.tex').write_text('\n'.join(lines) + '\n')
    with (ROOT / 'results/results_report_table.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(evidence[0]))
        writer.writeheader()
        writer.writerows(evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables-only', action='store_true', help='skip plots and PDF; standard library only')
    args = parser.parse_args()
    from patent_novelty.reporting.summary import main as summarize
    summarize()
    result_table()
    if args.tables_only:
        return
    env = dict(os.environ)
    env.setdefault('MPLCONFIGDIR', str(ROOT / 'report/.build/matplotlib'))
    subprocess.run([sys.executable, str(ROOT / 'run.py'), 'figures'], check=True, cwd=ROOT, env=env)
    compiler = shutil.which('tectonic')
    if not compiler:
        raise SystemExit('Tectonic is required for PDF compilation. See report/README.md.')
    build = ROOT / 'report/.build'
    build.mkdir(parents=True, exist_ok=True)
    subprocess.run([compiler, '--keep-logs', '--outdir', str(build), 'main.tex'], cwd=ROOT / 'report', check=True)
    shutil.copyfile(build / 'main.pdf', ROOT / 'report/report.pdf')
    print('Built report/report.pdf. Missing replication cells remain blank by design.')


if __name__ == '__main__':
    main()
