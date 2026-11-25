"""Internal development preparation entry point."""
import argparse
from pathlib import Path
from scania_outliers.config import load_config
from scania_outliers.pipelines.orchestrator import ScaniaOutlierPipeline

def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--stage',choices=['preprocess'],default='preprocess')
    parser.add_argument('--run-id')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    config=load_config(args.config)
    if not config.get('execution',{}).get('development_only'): parser.error('Development configuration required')
    pipeline=ScaniaOutlierPipeline(config,Path(args.config),args.run_id)
    try:
        if args.dry_run: pipeline.dry_run()
        else: pipeline.run()
    finally: pipeline.close()
    return 0
