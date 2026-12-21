"""Kiểm thử metric với điểm đã biết và chu trình huấn luyện - checkpoint - đánh giá của M2-Learned."""
import yaml

from common.metrics import verification_metrics
from model2_learned.synthetic import generate
from model2_learned.train import train, load_checkpoint
from model2_learned.evaluate import evaluate


def test_metrics_known_scores():
    metrics = verification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert metrics['roc_auc'] == 1 and metrics['eer'] == 0
    assert not metrics['far_0.001_supported']
    tied = verification_metrics([0, 1], [1., 1.])
    assert tied['eer'] == .5


def test_training_checkpoint_evaluation(tmp_path):
    cfg = yaml.safe_load(open('configs/smoke.yaml', encoding='utf-8'))
    cfg.update(data=str(tmp_path / 'synthetic.npz'), protocol=str(tmp_path / 'protocol.json'),
               output=str(tmp_path / 'training'), epochs=1)
    generate(cfg['data'])
    checkpoint, gradients = train(cfg)
    assert all(gradients[name] > 0 for name in ('identity', 'shrinkage'))
    model, payload = load_checkpoint(checkpoint)
    assert bool(model.preprocessor.fitted)
    assert payload['fit_identity_ids'] == sorted(payload['protocol']['split']['train'])
    first = evaluate(checkpoint, cfg['data'], tmp_path / 'eval1')
    second = evaluate(checkpoint, cfg['data'], tmp_path / 'eval2')
    assert first == second and first['synthetic']
    assert (tmp_path / 'eval1' / 'roc.png').exists()
    assert set(first['by_n']) == {'1', '2', '3', '5', '10'}
