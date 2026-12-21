"""Đánh giá checkpoint M2-Learned trên một split.

Thuộc pipeline M2-Learned CŨ (trước ITO-Net), chỉ chạy trên dữ liệu tổng hợp; không thuộc Model 2 cuối cùng (V2) và không có trong báo cáo.
"""
import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'model2-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve

from common.dataset import Embeddings, EpisodeDataset, validate_split
from common.metrics import verification_metrics
from common.utils import write_json
from .train import load_checkpoint, predict


def evaluate(checkpoint_path, data_path, output, split_name='test', device='cpu'):
    """Nạp checkpoint, chấm điểm split và ghi metric."""
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    torch.set_num_threads(checkpoint['config'].get('threads', 1))
    data = Embeddings.load(data_path)
    protocol = checkpoint['protocol']
    if data.fingerprint() != protocol['fingerprint']:
        raise ValueError("Evaluation data differs from saved protocol")
    validate_split(data, protocol['split'])
    if set(checkpoint['fit_identity_ids']) != set(protocol['split']['train']):
        raise ValueError("Preprocessing provenance mismatch")
    trials = protocol['trials'][split_name]
    dataset = EpisodeDataset(data, trials, protocol['split'][split_name])
    records = predict(model, dataset, device)
    frame = pd.DataFrame(records)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    threshold = checkpoint['threshold']
    frame['decision'] = (frame.logit >= threshold).astype(int)
    # Preserve sample-ID trials beside scores for Model 1 interoperability.
    write_json(output / 'trials.json', trials)
    frame.to_csv(output / 'scores.csv', index=False)
    result = dict(synthetic=data.synthetic, split=split_name, variant=model.variant,
                  threshold_from_validation=threshold, fingerprint=data.fingerprint(),
                  overall=verification_metrics(frame.label, frame.logit),
                  by_n={str(n): verification_metrics(g.label, g.logit) for n, g in frame.groupby('n')})
    negatives = frame.label == 0
    positives = ~negatives
    result['validation_operating_point'] = dict(
        far=float(frame.loc[negatives, 'decision'].mean()),
        tar=float(frame.loc[positives, 'decision'].mean()))
    result['diagnostics'] = {k: dict(mean=float(frame[k].mean()), min=float(frame[k].min()), max=float(frame[k].max()))
                             for k in ('w_A', 'delta_raw', 'delta_V')}
    write_json(output / 'metrics.json', result)
    far, tar, thresholds = roc_curve(frame.label, frame.logit, drop_intermediate=False)
    pd.DataFrame(dict(far=far, tar=tar, threshold=thresholds)).to_csv(output / 'roc.csv', index=False)
    plt.figure()
    plt.plot(far, tar)
    plt.xlabel('FAR'); plt.ylabel('TAR')
    plt.title(('SYNTHETIC — ' if data.synthetic else '') + model.variant)
    plt.savefig(output / 'roc.png'); plt.close()
    plt.figure()
    for label in (0, 1):
        plt.hist(frame.loc[frame.label == label, 'logit'], bins=20, alpha=0.5, label=str(label))
    plt.xlabel('Logit (B0: cosine)'); plt.legend()
    plt.title('SYNTHETIC' if data.synthetic else 'Verification score distributions')
    plt.savefig(output / 'score_distributions.png'); plt.close()
    return result


def main():
    """Điểm vào dòng lệnh."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', choices=['validation', 'test'], default='test')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data, args.output, args.split, args.device)


if __name__ == '__main__':
    main()
