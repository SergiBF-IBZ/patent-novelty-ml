"""Export report-sized tables from saved results; no training or data access.

Run from any directory with Python's standard library. Qwen exports transcribe
notebook snapshots, then checks them against full-precision local metrics exports.
Raw predictions are not bundled; provenance stays in CSV.
"""

import csv
import json

from patent_novelty.config import ROOT
RESULTS = ROOT / 'results'
KEYS = [('pre', 'y102'), ('pre', 'y103'), ('post', 'y102'), ('post', 'y103')]


def read_csv(name):
    with (RESULTS / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (RESULTS / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def snapshot_section(key):
    """Read the preserved source text without requiring an executable notebook."""
    path = RESULTS / 'provenance/qwen_notebook_snapshots.json'
    return json.loads(path.read_text())[key]['text']


def markdown_tables(text):
    tables, lines = [], []
    for line in text.splitlines() + ['']:
        if line.startswith('|'):
            lines.append([value.strip() for value in line.strip('|').split('|')])
        elif lines:
            tables.append([dict(zip(lines[0], row)) for row in lines[2:]])
            lines = []
    return tables



def verify_qwen_metrics(rows):
    """Check historical rounded values against retained exports, then use full precision."""
    zero = read_csv('provenance/qwen_zero_shot_metrics.csv')
    lora = read_csv('provenance/qwen_lora_metrics.csv')
    for row in rows:
        block, target = row['block'], row['target'][1:]
        if row['experiment'] == 'zero_shot':
            sources = []
            for mode in ('query_only', 'filing_context'):
                matches = [r for r in zero if (r['mode'], r['block'], r['target']) == (mode, block, target)]
                if len(matches) != 1 or matches[0]['complete'].lower() != 'true':
                    raise ValueError(f'Missing or incomplete zero-shot export: {mode}/{block}/{target}')
                sources.append(matches[0])
            filing, references = sources
            if any(int(r['n']) != int(row['n_test']) for r in sources):
                raise ValueError('Qwen zero-shot test cohort changed')
            values = dict(filing_auc=filing['auc'], references_auc=references['auc'],
                          matched_patentsberta_auc=filing['baseline_auc'])
            if abs(float(filing['baseline_auc']) - float(references['baseline_auc'])) > 1e-12:
                raise ValueError('Qwen zero-shot benchmark cohorts differ')
            source = 'results/provenance/qwen_zero_shot_metrics.csv'
        else:
            matches = [r for r in lora if (r['block'], r['target']) == (block, target)]
            if len(matches) != 1 or int(matches[0]['n']) != int(row['n_test']):
                raise ValueError('Missing LoRA export or changed test cohort')
            r = matches[0]
            mapping = dict(filing_auc='auc_claims', references_auc='auc_passages',
                matched_patentsberta_auc='auc_baseline', filing_macro_f1='macro_f1_claims',
                references_macro_f1='macro_f1_passages', matched_patentsberta_macro_f1='macro_f1_baseline',
                delta_auc='delta_auc_passages', delta_ci_low='delta_auc_ci_low', delta_ci_high='delta_auc_ci_high')
            values = {name: r[column] for name, column in mapping.items()}
            source = 'results/provenance/qwen_lora_metrics.csv'
        for key, value in values.items():
            if abs(float(row[key]) - float(value)) > 0.000051:
                raise ValueError(f'Qwen export disagrees with notebook: {block}/{target}/{key}')
        row.update(values)
        row['source_metrics'] = source
        row['provenance'] = 'checked_against_local_metrics_export_not_recomputed_from_predictions'
    return rows


def main():
    ensembles = [r for r in read_csv('results_prior_art_sweep_test.csv')
                 if r['source_file'] == 'final_seed_ensembles.csv']
    if len(ensembles) != 16:
        raise ValueError('Expected four context options for each of four cohort/target pairs')
    summary = []
    for block, target in KEYS:
        candidates = [r for r in ensembles if (r['block'], r['target']) == (block, target)]
        if len({r['name'] for r in candidates}) != 4 or len({r['n_test'] for r in candidates}) != 1:
            raise ValueError('Incomplete or unmatched ensemble comparison')
        baseline = next(r for r in candidates if r['name'] == 'context_no_prior_art')
        selected = max(candidates, key=lambda r: float(r['val_auc']))
        for role, row in [('claims_text', baseline), ('validation_selected', selected)]:
            summary.append(dict(block=block, target=target, role=role, model=row['name'],
                                n_test=int(float(row['n_test'])), val_auc=row['val_auc'],
                                test_auc=row['test_auc'], test_macro_f1=row['test_macro_f1'],
                                source_csv='results_prior_art_sweep_test.csv',
                                source_file=row['source_file']))
    paired = [r for r in read_csv('results_prior_art_sweep_paired.csv')
              if r['source_file'] == 'seed_paired.csv']
    if len(paired) != 12:
        raise ValueError('Expected twelve saved ensemble comparisons')

    zero = markdown_tables(snapshot_section('zero_shot_recap'))[0]
    lora, f1 = markdown_tables(snapshot_section('lora_pilot'))
    qwen = []
    for row in zero:
        qwen.append(dict(experiment='zero_shot', block={'Pre-AIA': 'pre', 'Post-AIA': 'post'}[row['Cohort']],
                         target='y' + row['Target'].replace('§', ''), n_test=row['Matched filings'],
                         filing_auc=row['Qwen filing'], references_auc=row['Qwen + references'],
                         matched_patentsberta_auc=row['PatentSBERTa'], filing_macro_f1='',
                         references_macro_f1='', matched_patentsberta_macro_f1='',
                         delta_auc='', delta_ci_low='', delta_ci_high='',
                         source_snapshot='results/provenance/qwen_notebook_snapshots.json', source_key='zero_shot_recap',
                         source_section='Qwen head-to-head / Final zero-shot test AUC',
                         provenance='rounded_notebook_snapshot'))
    for row in lora:
        scores = next(r for r in f1 if (r['block'], r['target']) == (row['block'], row['target']))
        qwen.append(dict(experiment='lora_pilot', block=row['block'], target='y' + row['target'],
                         n_test=row['n'], filing_auc=row['auc_claims'], references_auc=row['auc_passages'],
                         matched_patentsberta_auc=row['auc_baseline'], filing_macro_f1=scores['macro_f1_claims'],
                         references_macro_f1=scores['macro_f1_passages'],
                         matched_patentsberta_macro_f1=scores['macro_f1_baseline'],
                         delta_auc=row['delta_auc_passages'], delta_ci_low=row['delta_auc_ci_low'],
                         delta_ci_high=row['delta_auc_ci_high'],
                         source_snapshot='results/provenance/qwen_notebook_snapshots.json', source_key='lora_pilot',
                         source_section='20. Qwen3-4B LoRA with actual published claims',
                         provenance='rounded_notebook_snapshot'))
    if len(qwen) != 8 or len({(r['experiment'], r['block'], r['target']) for r in qwen}) != 8:
        raise ValueError('Expected eight distinct Qwen comparisons')

    write_csv('results_additional_summary.csv', summary)
    write_csv('results_additional_paired.csv', paired)
    write_csv('results_qwen_snapshot.csv', verify_qwen_metrics(qwen))
    table = [r'\begin{table}[t]', r'\centering\small',
             r'\caption{Additional filing-input experiments: test ROC-AUC. Three-seed frozen PatentSBERTa ensembles on matched filings (66,720 pre-AIA; 58,382 post-AIA). Context is selected by validation AUC separately per target; the four-centroid option also adds retrieval features. These cohorts differ slightly from the main baseline table.}',
             r'\label{tab:additional-text}', r'\begin{tabular}{lcccc}', r'\toprule',
             r'Model & Pre \S102 & Pre \S103 & Post \S102 & Post \S103 \\', r'\midrule']
    for role, label in [('claims_text', 'Claims-text ensemble'), ('validation_selected', '+ selected prior-art context')]:
        values = [next(r for r in summary if (r['block'], r['target'], r['role']) == (b, t, role))
                  for b, t in KEYS]
        table.append(label + ' & ' + ' & '.join(f"{float(r['test_auc']):.4f}" for r in values) + r' \\')
    table += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (ROOT / 'report/tables/additional_text_results.tex').write_text('\n'.join(table) + '\n')
    print('Exported 8 ensemble rows, 12 paired comparisons, 8 Qwen snapshot rows and one LaTeX table.')


if __name__ == '__main__':
    main()
