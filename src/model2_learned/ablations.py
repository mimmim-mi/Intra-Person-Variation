"""Train each variant independently against one persistent trial protocol."""
import argparse
from pathlib import Path

import yaml

from common.utils import write_json
from .model import VARIANTS
from .train import train
from .evaluate import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/model2.yaml')
    parser.add_argument('--variants', nargs='+', choices=[*VARIANTS, 'M2-fixed-vs-learned'], default=list(VARIANTS))
    args = parser.parse_args()
    base = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    variants = []
    for v in args.variants:
        variants.extend(('M2-stat', 'M2-learned') if v == 'M2-fixed-vs-learned' else (v,))
    results = {}
    for variant in dict.fromkeys(variants):
        cfg = dict(base, variant=variant, output=str(Path(base['output']) / variant))
        checkpoint, _ = train(cfg)
        results[variant] = evaluate(checkpoint, cfg['data'], Path(cfg['output']) / 'evaluation', device=cfg['device'])
    write_json(Path(base['output']) / 'ablations.json', results)


if __name__ == '__main__':
    main()
