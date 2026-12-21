"""Huấn luyện M2-Learned qua dòng lệnh. Fit thống kê và chọn checkpoint chỉ dùng train / validation.

Thuộc pipeline M2-Learned CŨ (trước ITO-Net), chỉ chạy trên dữ liệu tổng hợp; không thuộc Model 2 cuối cùng (V2) và không có trong báo cáo.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from common.dataset import Embeddings, EpisodeDataset, make_trials, split_identities, validate_split
from common.metrics import validation_threshold
from common.utils import seed_all, write_json
from .model import M2Learned
from .projection import Preprocessor


def batches(dataset, batch_size, seed=None):
    # Group by N so each forward has dense [B,N,512], without padding bias.
    rng = np.random.default_rng(seed)
    groups = {}
    for i, t in enumerate(dataset.trials):
        groups.setdefault(t['n'], []).append(i)
    packed = []
    for indices in groups.values():
        if seed is not None:
            rng.shuffle(indices)
        packed.extend(indices[start:start+batch_size] for start in range(0, len(indices), batch_size))
    if seed is not None:
        rng.shuffle(packed)
    for indices in packed:
        rows = [dataset[i] for i in indices]
        yield indices, tuple(torch.stack(items) for items in zip(*rows))


@torch.no_grad()
def predict(model, dataset, device, batch_size=32):
    """Chấm điểm mọi trial của dataset."""
    model.eval()
    records = [None] * len(dataset)
    for indices, tensors in batches(dataset, batch_size):
        e, p, labels = [t.to(device) for t in tensors]
        values = model(e, p)
        for j, index in enumerate(indices):
            records[index] = {k: float(v[j].cpu()) for k, v in values.items()}
            records[index].update(label=int(labels[j]), n=dataset.trials[index]['n'], trial=index)
    return records


def prepare_protocol(data, cfg, path):
    """Tạo hoặc đọc lại giao thức trial đã lưu (để mọi biến thể dùng chung)."""
    path = Path(path)
    if path.exists():
        protocol = json.loads(path.read_text(encoding='utf-8'))
        if protocol['fingerprint'] != data.fingerprint():
            raise ValueError("Protocol belongs to a different dataset/order")
        if protocol['sizes'] != cfg['sizes'] or protocol['trials_per_size'] != cfg['trials_per_size']:
            raise ValueError("Protocol trial configuration mismatch")
    else:
        split = split_identities(data, cfg['seed'])
        protocol = dict(fingerprint=data.fingerprint(), synthetic=data.synthetic, split=split,
                        sizes=cfg['sizes'], trials_per_size=cfg['trials_per_size'], seed=cfg['seed'])
        protocol['trials'] = {name: make_trials(data, ids, cfg['sizes'], cfg['trials_per_size'], cfg['seed'] + i)
                              for i, (name, ids) in enumerate(split.items())}
        write_json(path, protocol)
    validate_split(data, protocol['split'])
    for name, ids in protocol['split'].items():
        EpisodeDataset(data, protocol['trials'][name], ids)
    return protocol


def train(cfg):
    """Vòng huấn luyện với dừng sớm theo validation."""
    if min(cfg['epochs'], cfg['patience'], cfg['batch_size'], cfg['train_per_size']) < 1:
        raise ValueError("epochs, patience, batch size, episode count must be positive")
    seed_all(cfg['seed'])
    torch.set_num_threads(cfg.get('threads', 1))
    device = torch.device(cfg['device'])
    data = Embeddings.load(cfg['data'])
    protocol = prepare_protocol(data, cfg, cfg['protocol'])
    split = protocol['split']
    pre = Preprocessor(cfg['projection_dim'], cfg['epsilon']).fit(data, split)
    model = M2Learned(pre, cfg['variant'], cfg['kappa'], cfg['lambda_v'], cfg['gamma']).to(device)
    validation = EpisodeDataset(data, protocol['trials']['validation'], split['validation'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    best, stale, history = float('inf'), 0, []
    output = Path(cfg['output'])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'config.json', cfg)
    gradient_report = {}
    for epoch in range(cfg['epochs']):
        trials = make_trials(data, split['train'], cfg['sizes'], cfg['train_per_size'],
                             cfg['seed'] + 100 + epoch, cfg.get('semi_hard', False))
        training = EpisodeDataset(data, trials, split['train'])
        model.train()
        train_loss = 0.
        for _, tensors in batches(training, cfg['batch_size'], cfg['seed'] + epoch):
            e, p, labels = [t.to(device) for t in tensors]
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(e, p)['logit'], labels)
            if cfg['variant'] != 'B0':
                loss.backward()
                for name in ('identity', 'shrinkage'):
                    params = list(getattr(model, name).parameters())
                    norm = sum(float(t.grad.detach().square().sum()) for t in params if t.grad is not None) ** 0.5
                    if not np.isfinite(norm):
                        raise RuntimeError(f"Non-finite {name} gradient")
                    gradient_report[name] = max(gradient_report.get(name, 0.), norm)
                optimizer.step()
            train_loss += float(loss.detach()) * len(labels)
        records = predict(model, validation, device, cfg['batch_size'])
        logits = torch.tensor([r['logit'] for r in records])
        labels = torch.tensor([r['label'] for r in records], dtype=torch.float32)
        val_loss = float(F.binary_cross_entropy_with_logits(logits, labels))
        history.append(dict(epoch=epoch + 1, train_loss=train_loss / len(training), validation_loss=val_loss))
        print(json.dumps(history[-1]), flush=True)
        if val_loss < best:
            best, stale = val_loss, 0
            payload = dict(state=model.state_dict(), config=cfg, protocol=protocol,
                           fit_identity_ids=pre.fit_identity_ids, epoch=epoch + 1,
                           threshold=validation_threshold(labels.numpy(), logits.numpy()))
            torch.save(payload, output / 'best.pt')
        else:
            stale += 1
        if stale >= cfg['patience']:
            break
    write_json(output / 'history.json', history)
    write_json(output / 'gradients.json', gradient_report)
    return output / 'best.pt', gradient_report


def load_checkpoint(path, device='cpu'):
    """Nạp checkpoint và dựng lại mô hình theo cấu hình đã lưu."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = checkpoint['config']
    model = M2Learned(Preprocessor(cfg['projection_dim'], cfg['epsilon']), cfg['variant'],
                      cfg['kappa'], cfg['lambda_v'], cfg['gamma']).to(device)
    model.load_state_dict(checkpoint['state'])
    model.preprocessor.fit_identity_ids = checkpoint['fit_identity_ids']
    return model, checkpoint


def main():
    """Điểm vào dòng lệnh."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/model2.yaml')
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    train(cfg)


if __name__ == '__main__':
    main()
