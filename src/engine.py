"""Phase 2 engine: same public API the dashboard already uses, powered by the full Detector.
    LiveEngine().fit()                    loads models/detector.joblib (trained in the Phase 2 notebook) or trains a fresh one
    .score_trace(role, events)            per-step dicts: risk 0-100, component scores, reasons, top deviating signals
    .transition_matrix(role)              learned normal behaviour
    .prof[role]                           allowed tools / resources / payload caps
    .adapt(role, events)                  analyst-confirmed benign trace updates the profile
"""
from pathlib import Path
import numpy as np
import joblib
from simulate import ROLES, sample_normal
from detect import Detector, ALL, LABEL


class LiveEngine:
    def __init__(self, seed=0):
        self.seed, self.det, self.prof = seed, None, {}

    def fit(self):
        f = Path(__file__).resolve().parent.parent / "models" / "detector.joblib"
        if f.exists():
            try:
                self.det = joblib.load(f)
            except Exception as ex:                            # e.g. a different scikit-learn version on the server
                print("saved model could not be loaded (", type(ex).__name__, ") - training a fresh one")
        if self.det is None:                                   # no usable model: train a fresh one on simulated normal traces
            rng, roles = np.random.default_rng(self.seed), list(ROLES)
            train = [dict(role=r, events=sample_normal(r, rng)) for _ in range(1200) for r in roles]
            self.det = Detector(seed=self.seed).fit(train)
            peaks = [x["hybrid"].max() for r in roles for x in self.det.score_batch(r, [sample_normal(r, rng) for _ in range(150)])]
            self.det.rec_thr = round(100 * float(np.quantile(peaks, 0.98)))     # threshold tuned for ~2% false alarms
        self.prof = self.det.profile.public()
        self.rec_thr = int(getattr(self.det, "rec_thr", 60))      # alert threshold tuned for 2% false alarms
        return self

    def score_trace(self, role, evs):
        r = self.det.score_batch(role, [evs])[0]
        mu, sd = self.det.stats[role]
        out, allr = [], []
        hy = 100 * r["hybrid"]
        for k in range(len(evs)):
            allr += r["reasons"][k]
            z = (r["X"][k] - mu) / sd
            top = [(LABEL[ALL[i]], float(z[i])) for i in np.argsort(-np.abs(z))[:3]]
            delta = float(hy[k] - (hy[k - 1] if k else 0.0))
            out.append(dict(step=k + 1, risk=100 * r["hybrid"][k], delta=delta, trigger=bool(r["reasons"][k]) or delta >= 10, rules=100 * r["rules"][k], iforest=100 * r["if_full"][k],
                            markov=100 * r["markov"][k], ocsvm=100 * r["ocsvm"][k], lof=100 * r["lof"][k], surprisal=float(r["sur"][k]),
                            new_reasons=r["reasons"][k], all_reasons=list(allr), top=top))
        return out

    def transition_matrix(self, role):
        return self.det.profile.transition_matrix(role)

    def adapt(self, role, evs):
        self.det.adapt(role, evs)
