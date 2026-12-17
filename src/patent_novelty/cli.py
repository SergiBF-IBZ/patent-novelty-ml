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
    'baseline': ('models.tabular.literature_logistic', 'Evaluate majority/logistic baselines on controls and literature features'),
    'replication': ('evaluation.replication', 'Evaluate training-only literature associations'),
    'text-tfidf': ('models.tfidf_logistic', 'Evaluate logistic regression on TF-IDF and SVD text'),
    'text-logistic': ('models.patentsberta.evaluate_logistic', 'Evaluate frozen PatentSBERTa logistic models'),
    'text-mlp': ('models.patentsberta.train_mlp', 'Train/evaluate MLPs on frozen PatentSBERTa embeddings'),
    'text-tune': ('models.patentsberta.tune_mlp', 'Select the title/abstract MLP configuration'),
    'first-claim-pilot': ('models.patentsberta.pilot_claim_representation', 'Reproduce the report’s matched first-claim pilot'),
    'window-pilot': ('models.patentsberta.pilot_encoder_window', 'Select the encoder window used in the claims workflow'),
    'claims-encode': ('models.patentsberta.claims_pipeline', 'Encode claim views and run the DDP experiment'),
    'claims-select': ('models.patentsberta.select_claims_mlp', 'Select full-cohort claims architectures'),
    'corpus': ('data.historical_corpus', 'Build the historical US comparison corpus'),
    'expansion': ('models.prior_art.corpus_similarity_logistic', 'Evaluate logistic similarity models across historical patent pools'),
    'neighborhoods': ('features.neighborhoods', 'Retrieve earlier-document neighborhoods'),
    'retrieval-train': ('models.prior_art.compare_models', 'Compare prior-art logistic, boosted-tree, MLP and context models'),
    'retrieval-ensemble': ('models.prior_art.seed_ensemble', 'Replicate and aggregate the three-seed ensembles'),
    'passages': ('features.passages', 'Prepare published-claim passages for the Qwen experiment'),
    'examiner': ('models.tabular.examiner_logistic', 'Evaluate examiner-history models'),
    'examiner-neural': ('models.tabular.examiner_mlp', 'Evaluate examiner-feature MLPs with binary or joint outcomes'),
    'reliability': ('evaluation.examiner_reliability', 'Check examiner split-half reliability'),
    'deciles': ('evaluation.deciles', 'Report observed rejection rates across ten predicted-risk groups'),
    'stability': ('evaluation.stability', 'Run temporal and parsing-flag sensitivity checks'),
    'qwen-prepare': ('models.qwen3.prepare_inputs', 'Prepare Qwen filing/reference inputs'),
    'qwen-evaluate': ('models.qwen3.prompt_classifier', 'Evaluate the frozen Qwen3 prompt classifier'),
    'qwen-lora': ('models.qwen3.lora_classifier', 'Prepare, train or report the Qwen3 LoRA classifier'),
    'qwen-metrics': ('models.qwen3.evaluate_predictions', 'Export matched Qwen metrics without monitoring tools'),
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
