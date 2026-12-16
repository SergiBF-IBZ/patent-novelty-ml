"""Explicit, lazy command dispatch; importing the package never starts a job."""
import argparse
import runpy
import sys

COMMANDS = {
    'report': ('reporting.build', 'Rebuild report tables, figures and PDF from saved results'),
    'check': ('diagnostics.submission', 'Check code and unfinished submission items'),
    'summary': ('reporting.summary', 'Export compact result CSVs and the additional table'),
    'figures': ('reporting.figures', 'Rebuild baseline tables and figures'),
    'targets': ('data.targets', 'Select the applications in scope'),
    'extract-text': ('data.text', 'Extract HUPD patent text'),
    'download-labels': ('data.download_labels', 'Download post-AIA labels from the USPTO API'),
    'labels': ('data.labels', 'Build post-AIA labels'),
    'applications': ('data.applications', 'Build the shared applications table'),
    'sample': ('data.sample', 'Build a small data bundle'),
    'claims': ('features.claims', 'Build claim counts and lengths'),
    'familiarity': ('features.familiarity', 'Build Fleming-style familiarity'),
    'foster': ('features.foster', 'Build Foster-style novelty measures'),
    'new-words': ('features.new_words', 'Build historical new-word counts'),
    'embeddings': ('features.embeddings', 'Build TF-IDF or PatentSBERTa vectors'),
    'similarity': ('features.similarity', 'Build earlier-document similarity features'),
    'baseline': ('models.baseline', 'Evaluate the controls and literature-feature ladder'),
    'replication': ('evaluation.replication', 'Evaluate training-only literature associations'),
    'text-tfidf': ('models.text.tfidf', 'Evaluate sparse TF-IDF and SVD text models'),
    'text-logistic': ('models.text.logistic', 'Evaluate frozen PatentSBERTa logistic models'),
    'text-mlp': ('models.text.mlp', 'Evaluate the text MLP'),
    'text-tune': ('models.text.tuning', 'Select the title/abstract MLP configuration'),
    'first-claim-pilot': ('models.text.first_claim_pilot', 'Reproduce the report’s matched first-claim pilot'),
    'window-pilot': ('models.text.window_pilot', 'Select the encoder window used in the claims workflow'),
    'claims-encode': ('models.text.claims', 'Encode claim views and run the DDP experiment'),
    'claims-select': ('models.text.selection', 'Select full-cohort claims architectures'),
    'corpus': ('data.historical_corpus', 'Build the historical US comparison corpus'),
    'expansion': ('models.retrieval.expansion', 'Evaluate HUPD and expanded comparison pools'),
    'neighborhoods': ('features.neighborhoods', 'Retrieve earlier-document neighborhoods'),
    'retrieval-train': ('models.retrieval.sweep', 'Train retained retrieval-model candidates'),
    'retrieval-ensemble': ('models.retrieval.ensemble', 'Replicate and aggregate the three-seed ensembles'),
    'passages': ('features.passages', 'Prepare published-claim passages for the Qwen experiment'),
    'examiner': ('models.examiner.logistic', 'Evaluate examiner-history models'),
    'examiner-neural': ('models.examiner.neural', 'Evaluate examiner MLP and joint outcomes'),
    'reliability': ('evaluation.examiner_reliability', 'Check examiner split-half reliability'),
    'stability': ('evaluation.stability', 'Run temporal and parsing-flag sensitivity checks'),
    'qwen-prepare': ('models.qwen.prepare', 'Prepare Qwen filing/reference inputs'),
    'qwen-evaluate': ('models.qwen.zero_shot', 'Evaluate frozen Qwen'),
    'qwen-lora': ('models.qwen.lora', 'Prepare, train or report the Qwen LoRA pilot'),
    'qwen-metrics': ('models.qwen.metrics', 'Export matched Qwen metrics without monitoring tools'),
    'audit-data': ('diagnostics.data_checks', 'Reproduce the shared data-quality audit'),
    'audit-years': ('diagnostics.year_comparability', 'Reproduce filing-year comparability checks'),
    'audit-claims': ('diagnostics.claims_checks', 'Check claim parsing and citation lookback'),
    'audit-patentsview': ('diagnostics.patentsview', 'Check PatentsView metadata'),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    description = '\n'.join(f'  {name:22} {details[1]}' for name, details in COMMANDS.items())
    parser = argparse.ArgumentParser(description='Patent novelty research commands',
                                     epilog=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=COMMANDS, nargs='?', help='workflow to run')
    if not args or args[0] in ('-h', '--help'):
        parser.print_help()
        return
    command = parser.parse_args(args[:1]).command
    module = 'patent_novelty.' + COMMANDS[command][0]
    sys.argv = [module, *args[1:]]
    runpy.run_module(module, run_name='__main__')
