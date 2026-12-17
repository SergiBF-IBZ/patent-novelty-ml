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
    ('Controls + claim statistics (trees)', 'results_literature_trees.csv', 'features', 'basic'),
    ('Literature measures with controls', None, None, None),
    ('Familiarity', CLASSIC, 'model', 'controls + familiarity'),
    ('Foster measures', CLASSIC, 'model', 'controls + foster'),
    ('New-word counts', CLASSIC, 'model', 'controls + new_words'),
    ('All measures + claim statistics', CLASSIC, 'model', 'controls + all features'),
    ('All measures + claim statistics (trees)', 'results_literature_trees.csv', 'features', 'literature'),
    ('Application text and retrieved evidence', None, None, None),
    ('Title/abstract embedding LR', 'results_patentsberta_logistic.csv', 'features', 'controls_claims_embeddings'),
    ('Title/abstract embedding MLP', 'results_patentsberta_tuned.csv', 'features', 'controls_claims_embeddings'),
    ('Claims-text ensemble', 'results_additional_summary.csv', 'role', 'claims_text'),
    ('+ validation-selected context', 'results_additional_summary.csv', 'role', 'validation_selected'),
    ('Examiner-conditioned predictors', None, None, None),
    ('Controls + claims + examiner (LR)', 'results_examiner.csv', 'model', 'controls + claims + examiner'),
    ('Controls + claims + examiner (MLP)', 'results_neural.csv', 'model', 'neural network (64,)'),
]


# Keep classifier architecture separate from the information supplied to it.
TABLE_MODELS = {
    'Constant score': ('Constant predictor', 'None'),
    'Controls': ('Logistic regression', 'Controls'),
    'Controls + claim statistics': ('Logistic regression', 'Controls + claim statistics'),
    'Controls + claim statistics (trees)': ('Gradient-boosted trees', 'Controls + claim statistics'),
    'All measures + claim statistics (trees)': ('Gradient-boosted trees', 'Controls + claim statistics + all novelty measures'),
    'Title/abstract embedding LR': ('Logistic regression', 'Controls + claim statistics + title/abstract embedding'),
    'Familiarity': ('Logistic regression', 'Controls + familiarity'),
    'Foster measures': ('Logistic regression', 'Controls + Foster measures'),
    'New-word counts': ('Logistic regression', 'Controls + new-word counts'),
    'All measures + claim statistics': ('Logistic regression', 'Controls + claim statistics + all novelty measures'),
    'Title/abstract embedding MLP': ('MLP (256, 64)', 'Controls + claim statistics + title/abstract embedding'),
    'Claims-text ensemble': ('Branched MLP ensemble', 'Controls + claim statistics + two text embeddings'),
    '+ validation-selected context': ('Context MLP ensemble', 'Same inputs + retrieved context; similarity features for attention variant'),
    'Controls + claims + examiner (LR)': ('Logistic regression', 'Controls + claim statistics + examiner history'),
    'Controls + claims + examiner (MLP)': ('MLP (64)', 'Controls + claim statistics + examiner history'),
}


def result_table():
    body, evidence = [], []
    for label, filename, column, value in ROWS:
        if filename is None:
            if body:
                body.append(r'\midrule')
            body.append(r'\multicolumn{6}{l}{\textit{' + label + r'}} \\')
            continue
        architecture, features = TABLE_MODELS[label]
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
            evidence.append(dict(label=label, architecture=architecture, features=features, block=block, target=target, test_auc=auc,
                                 source_csv=filename, selector_column=column, selector_value=value,
                                 n_test=r.get('n_test', ''), status='available' if auc else 'pending'))
        body.append(architecture + ' & ' + features + ' & ' + ' & '.join(cells) + r' \\')
    lines = [r'\begin{table*}[t]', r'\centering\small',
             r'\caption{Test ROC-AUC by period and rejection ground. Parentheses denote MLP hidden-layer widths. Claims/context models use slightly smaller test cohorts (Appendix~\ref{app:impl}); cross-cohort comparisons are descriptive.}',
             r'\label{tab:report}', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{p{3.9cm}p{7.1cm}rrrr}', r'\toprule',
             r'Architecture & Input features & \multicolumn{2}{c}{Pre-AIA} & \multicolumn{2}{c}{Post-AIA} \\',
             r' & & \S102 & \S103 & \S102 & \S103 \\',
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
