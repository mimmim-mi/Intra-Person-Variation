"""Chính sách chuyển pha / dừng sớm của ITO-Net.

Thuộc hướng KHẢO SÁT ITO-Net (báo cáo mục 3.4.1), không thuộc Model 2 cuối cùng (V2).
"""

PHASES = ("1", "2a", "2b")


def phase_decision(phase, step, cfg, stats, metrics, early, baseline=None):
    """Quyết định pha hiện tại: tiếp tục, hoàn thành hay dừng, dựa vào số bước, độ ổn định và metric validation."""
    capped = step >= cfg["phases"][phase]["iterations"]
    if cfg["profile"] != "official":
        return "COMPLETE" if capped else None
    ei = cfg["evaluation_interval"]
    auc = metrics["overall"]["population"].get("roc_auc")
    delta = metrics["delta_auc"]
    if phase == "1":
        passed = (stats is not None and stats["effective_rank"] >= 64 and stats["mean_std"] >= .9
                  and stats["dictionary"] <= .05 and stats["within_between_ratio"] >= .1
                  and auc is not None and auc >= .90)
        if step >= 15 * ei and passed and (capped or early["stale"] >= cfg["eer_patience"]):
            return "COMPLETE"
        if capped:
            return "FAILED_GATE" if stats is not None and auc is not None else "INCONCLUSIVE"
    elif phase == "2a":
        if step == 10 * ei and delta is not None and metrics["gain_gap"] is not None:
            if delta <= .001 and metrics["gain_gap"] <= 0:
                return "K1_EARLY_STOP"
        if capped or (step >= 8 * ei and early["stale"] >= 4):
            return "COMPLETE" if delta is not None else "INCONCLUSIVE"
    elif capped:
        if auc is None or delta is None or baseline is None or any(v is None for v in baseline.values()):
            return "INCONCLUSIVE"
        return "COMPLETE" if auc >= baseline["auc"] - .002 and delta >= baseline["delta"] - .002 else "REJECTED_2B"
    return None
