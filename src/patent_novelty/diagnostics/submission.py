"""Check report inputs and list unfinished submission work without modifying files."""
import argparse
import ast
import csv
import json
import re
import sys

from patent_novelty.config import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true', help='exit nonzero for pending submission items')
    parser.add_argument('--data', action='store_true', help='also check local core feature inputs')
    args = parser.parse_args()
    failures, pending = [], []
    for folder in ('src',):
        for path in (ROOT / folder).rglob('*.py'):
            try:
                ast.parse(path.read_text(), filename=str(path))
            except SyntaxError as error:
                failures.append(str(error))
    for path in (ROOT / 'notebooks').glob('*.ipynb'):
        try:
            json.loads(path.read_text())
        except ValueError as error:
            failures.append(f'{path.name}: {error}')
    summary = ROOT / 'results/results_additional_summary.csv'
    if summary.exists():
        rows = list(csv.DictReader(summary.open()))
        keys = {(r['block'], r['target'], r['role']) for r in rows}
        if len(rows) != 8 or len(keys) != 8:
            failures.append('Expected eight unique compact ensemble results')
    else:
        failures.append('Missing results_additional_summary.csv; run run.py report --tables-only')
    for name in ('results_replication_associations.csv', 'results_replication_by_field.csv',
                 'results_replication_field_distributions.csv',
                 'results_controls_claims_basic_familiarity_foster_new_words.csv'):
        if not (ROOT / 'results' / name).is_file():
            pending.append(f'Daniela export: results/{name}')
    if args.data:
        for name in ('processed/applications.parquet', 'features/claims_basic.parquet',
                     'features/familiarity.parquet', 'features/foster.parquet', 'features/new_words.parquet'):
            if not (ROOT / 'data' / name).is_file():
                pending.append(f'Local model input: data/{name}')
    metadata = json.loads((ROOT / 'report/submission.json').read_text())
    if not re.fullmatch(r'https://github\.com/[^/]+/[^/]+/tree/[0-9a-f]{40}', metadata['final_commit_url']):
        pending.append('Final GitHub URL must identify the exact submitted commit')
    if not metadata['data_snapshot_url'] or not re.fullmatch(r'[0-9a-f]{64}', metadata['data_snapshot_sha256']):
        pending.append('External data snapshot URL and SHA-256')
    for key in ('training_environment_verified', 'qwen_cluster_metrics_verified', 'authors_reviewed_report_and_ai_disclosure'):
        if metadata[key] is not True:
            pending.append(key.replace('_', ' '))
    print(f'Checks: {len(failures)} errors; {len(pending)} pending submission items.')
    for value in failures:
        print('ERROR:', value)
    for value in pending:
        print('PENDING:', value)
    print('This check does not train models, verify remote links, or replace a scientific review.')
    return int(bool(failures or (args.strict and pending)))


if __name__ == '__main__':
    sys.exit(main())
