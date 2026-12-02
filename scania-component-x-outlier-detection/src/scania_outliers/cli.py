"""Native CLI for the SCANIA study; no processing logic here."""
import argparse
import json
import sys
from scania_outliers.pipelines.study import ScaniaStudy, COMMANDS, BUDGET_OPTIONS, MODELS, SEEDS

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='stage', required=True)
    for stage,command in COMMANDS.items():
        sub=subs.add_parser(stage)
        sub.add_argument('--config',default='config/config.study.yaml')
        sub.add_argument('--study')
        if command.model_required or stage=='freeze': sub.add_argument('--model',choices=MODELS,required=command.model_required)
        if command.seed_allowed: sub.add_argument('--seed',type=int,choices=SEEDS,required=stage in ('confirm','fit','evaluate'))
        for key in BUDGET_OPTIONS.get(stage, ()): sub.add_argument('--'+key.replace('_','-'),type=int,default=None)
    a=vars(parser.parse_args(argv)); stage=a.pop('stage'); config=a.pop('config'); name=a.pop('study')
    study=ScaniaStudy(config,name)
    model=a.pop('model',None); seed=a.pop('seed',None)
    try:
        result=study.execute(stage,model,seed,**{k:v for k,v in a.items() if v is not None})
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    if stage=='status': print(json.dumps(result,indent=2))
    return 0
