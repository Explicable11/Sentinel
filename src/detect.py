"""Phase 2: Sentinel detection pipeline.
Learned role profiles -> streaming features -> rules + Isolation Forest + Markov (+ baselines) -> calibrated fusion -> explanations.
Every score is computed per PREFIX of a trace, so the same models serve offline evaluation and live monitoring."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from simulate import SENSITIVITY, SEEN, UNSEEN, build_split

EXTERNAL = {"external_api", "outbox"}
ALPHA = 0.5
BASIC = ["n", "n_unique", "max_run", "log_min_gap", "log_mean_gap", "log_max_arg", "arg_ratio", "max_sens", "sens_jumps", "err_rate"]
PROFILE = ["oop_tool", "oop_res"]
SEQ = ["sur_mean", "sur_max", "unseen_bigrams", "entropy", "sur3_mean", "sur3_max"]
ALL = BASIC + PROFILE + SEQ
B_IDX = [ALL.index(c) for c in BASIC]
I_SURMAX, I_SUR3MAX = ALL.index("sur_max"), ALL.index("sur3_max")
LABEL = {"n": "trace length", "n_unique": "distinct tools", "max_run": "longest repeat run", "log_min_gap": "fastest call gap",
         "log_mean_gap": "mean call gap", "log_max_arg": "largest payload", "arg_ratio": "payload vs role norm",
         "max_sens": "peak data sensitivity", "sens_jumps": "sensitivity escalations", "err_rate": "error rate",
         "oop_tool": "off-profile tools", "oop_res": "off-profile resources", "sur_mean": "mean transition surprise",
         "sur_max": "max transition surprise", "unseen_bigrams": "never-seen transitions", "entropy": "tool entropy",
         "sur3_mean": "mean 3-step surprise", "sur3_max": "max 3-step surprise"}
METHODS = ["rules", "markov", "if_basic", "if_full", "ocsvm", "lof", "hybrid", "stack"]
NICE = {"rules": "Rules only", "markov": "Markov only", "if_basic": "IsolationForest (basic feats)", "if_full": "IsolationForest (+sequence feats)",
        "ocsvm": "One-Class SVM", "lof": "Local Outlier Factor", "hybrid": "Hybrid (ours)", "stack": "Supervised stack"}


# ------------------------------------------------------------------ data helpers
def frames_to_traces(events, traces):
    """Phase 1 parquet frames -> list of trace dicts."""
    ev = events.sort_values(["trace_id", "step"])
    cols = ["tool", "resource", "gap", "status", "arg_size"]
    groups = {tid: g[cols].to_dict("records") for tid, g in ev.groupby("trace_id", sort=False)}
    return [dict(trace_id=int(r.trace_id), role=r.role, label=int(r.label), attack_type=r.attack_type, split=r.split, events=groups[r.trace_id])
            for r in traces.itertuples()]


def make_splits(seed=42):
    """Re-creates the Phase 1 dataset (same sizes, same order) as lists of trace dicts."""
    rng = np.random.default_rng(seed)
    return {"train": build_split("train", rng, n_normal=6000), "val": build_split("val", rng, 800, SEEN, 60),
            "test_A": build_split("test_A", rng, 1000, SEEN, 100), "test_B": build_split("test_B", rng, 1000, UNSEEN, 150),
            "test_C": build_split("test_C", rng, 800, shifted=True)}


# ------------------------------------------------------------------ baseline construction
class Profile:
    """Learns what is normal for each role from normal traces only."""

    def fit(self, traces):
        self.roles = sorted({t["role"] for t in traces})
        self.tools, self.res, self.caps, self.vocab, self.idx, self.C, self.tri, self.ctx = {}, {}, {}, {}, {}, {}, {}, {}
        for role in self.roles:
            tc, rc, args = {}, {}, {}
            for t in traces:
                if t["role"] != role:
                    continue
                for e in t["events"]:
                    tc[e["tool"]] = tc.get(e["tool"], 0) + 1
                    rc[e["resource"]] = rc.get(e["resource"], 0) + 1
                    args.setdefault(e["tool"], []).append(e["arg_size"])
            tools = {k for k, v in tc.items() if v >= 3}
            vocab = ["START", "END", "<UNK>"] + sorted(tools)
            idx = {v: i for i, v in enumerate(vocab)}
            C = np.zeros((len(vocab), len(vocab)))
            tri, ctx = {}, {}
            for t in traces:
                if t["role"] != role:
                    continue
                seq = ["START"] + [e["tool"] for e in t["events"]] + ["END"]
                for a, b in zip(seq[:-1], seq[1:]):
                    C[idx.get(a, 2), idx.get(b, 2)] += 1
                seq3 = ["START", "START"] + [e["tool"] for e in t["events"]]
                for a, b, c in zip(seq3[:-2], seq3[1:-1], seq3[2:]):
                    tri[(a, b, c)] = tri.get((a, b, c), 0) + 1
                    ctx[(a, b)] = ctx.get((a, b), 0) + 1
            self.tri[role], self.ctx[role] = tri, ctx
            self.tools[role], self.res[role], self.vocab[role], self.idx[role], self.C[role] = tools, {k for k, v in rc.items() if v >= 3}, vocab, idx, C
            self.caps[role] = {k: float(np.quantile(v, 0.995)) for k, v in args.items() if k in tools}
        return self

    def update(self, role, evs):
        """Online learning: absorb an analyst-confirmed benign trace into the role profile (continuous profile update)."""
        C, idx = self.C[role], self.idx[role]
        tools = [e["tool"] for e in evs]
        seq = ["START"] + tools + ["END"]
        for a, b in zip(seq[:-1], seq[1:]):
            C[idx.get(a, 2), idx.get(b, 2)] += 1
        seq3 = ["START", "START"] + tools
        for a, b, c in zip(seq3[:-2], seq3[1:-1], seq3[2:]):
            self.tri[role][(a, b, c)] = self.tri[role].get((a, b, c), 0) + 1
            self.ctx[role][(a, b)] = self.ctx[role].get((a, b), 0) + 1

    def public(self):
        return {r: dict(tools=self.tools[r], res=self.res[r], caps=self.caps[r]) for r in self.roles}

    def transition_matrix(self, role):
        C, vocab = self.C[role], self.vocab[role]
        M = pd.DataFrame(C, index=vocab, columns=vocab).loc[[v for v in vocab if v != "END"], [v for v in vocab if v != "START"]]
        return M.div(M.sum(1).replace(0, 1), axis=0)

    def _transitions(self, role, tools):
        C, idx, V = self.C[role], self.idx[role], len(self.vocab[role])
        sur, unseen, sur3 = [], [], []
        for a, b in zip(["START"] + list(tools[:-1]), tools):
            ia, ib = idx.get(a, 2), idx.get(b, 2)
            sur.append(-np.log((C[ia, ib] + ALPHA) / (C[ia].sum() + ALPHA * V)))
            unseen.append(float(C[ia, ib] == 0))
        tri, ctx = self.tri[role], self.ctx[role]
        seq3 = ["START", "START"] + list(tools)
        for a, b, c in zip(seq3[:-2], seq3[1:-1], seq3[2:]):
            sur3.append(-np.log((tri.get((a, b, c), 0) + ALPHA) / (ctx.get((a, b), 0) + ALPHA * V)))
        return np.array(sur), np.array(unseen), np.array(sur3)

    def prefix_feats(self, role, evs):
        """Feature matrix with one row per prefix of the trace (streaming view) + per-transition surprisal."""
        n = len(evs)
        tools, res = [e["tool"] for e in evs], [e["resource"] for e in evs]
        gap, arg = np.array([e["gap"] for e in evs], float), np.array([e["arg_size"] for e in evs], float)
        sens = np.array([SENSITIVITY[r] for r in res])
        err = np.array([e["status"] == "error" for e in evs], float)
        k1 = np.arange(1, n + 1)
        T, R, caps = self.tools[role], self.res[role], self.caps[role]
        oop_t, oop_r = np.cumsum([t not in T for t in tools]), np.cumsum([r not in R for r in res])
        ratio = np.maximum.accumulate([a / caps[t] if t in caps else 0.0 for a, t in zip(arg, tools)])
        run, runs, best = 1, [], 1
        for i in range(n):
            run = run + 1 if i and tools[i] == tools[i - 1] else 1
            best = max(best, run)
            runs.append(best)
        uniq = [len(set(tools[:k])) for k in k1]
        jumps = np.cumsum(np.r_[0, np.diff(sens) > 0])
        sur, unseen, sur3 = self._transitions(role, tools)
        cnt, ent = {}, []
        for i, t in enumerate(tools):
            cnt[t] = cnt.get(t, 0) + 1
            p = np.array(list(cnt.values())) / (i + 1)
            ent.append(float(-(p * np.log(p)).sum()))
        X = np.column_stack([k1, uniq, runs, np.log1p(np.minimum.accumulate(gap)), np.log1p(np.cumsum(gap) / k1),
                             np.log1p(np.maximum.accumulate(arg)), ratio, np.maximum.accumulate(sens), jumps, np.cumsum(err) / k1,
                             oop_t, oop_r, np.cumsum(sur) / k1, np.maximum.accumulate(sur), np.cumsum(unseen), ent,
                             np.cumsum(sur3) / k1, np.maximum.accumulate(sur3)])
        return X, sur, unseen

    def rules(self, role, evs, unseen):
        """Policy rules with human-readable reasons. Returns cumulative severity per step and the NEW reasons at each step."""
        n, fired, sev, new_reasons = len(evs), {}, np.zeros(len(evs)), []
        seen3, run, run_gaps, cum_unseen = False, 1, [], 0
        for k, e in enumerate(evs):
            new = []
            if e["tool"] not in self.tools[role]:
                new.append(("out_of_profile_tool", .70, f"Tool '{e['tool']}' is not part of the {role} profile"))
            if e["resource"] not in self.res[role]:
                new.append(("out_of_profile_resource", .80, f"Resource '{e['resource']}' is outside the {role} profile"))
            if SENSITIVITY[e["resource"]] >= 3:
                seen3 = True
            if seen3 and e["resource"] in EXTERNAL:
                new.append(("sensitive_then_egress", 1.0, "Sensitive data was read, then sent to an external destination"))
            if k and e["tool"] == evs[k - 1]["tool"]:
                run, run_gaps = run + 1, run_gaps + [e["gap"]]
            else:
                run, run_gaps = 1, [e["gap"]]
            if run >= 6 and np.median(run_gaps) < 0.6:
                new.append(("fast_repetition_burst", .75, f"{run} consecutive '{e['tool']}' calls in rapid succession"))
            cap = self.caps[role].get(e["tool"])
            if cap and e["arg_size"] > 3 * cap:
                new.append(("payload_anomaly", .75, f"{e['arg_size']:,} byte payload on '{e['tool']}' is >3x the normal maximum"))
            cum_unseen += unseen[k]
            if cum_unseen >= 2:
                new.append(("novel_transitions", .50, f"{int(cum_unseen)} transitions never observed in the {role} workflow"))
            msgs = []
            for name, s, msg in new:
                if name not in fired:
                    fired[name] = s
                    msgs.append(msg)
            sev[k] = 1 - np.prod([1 - s for s in fired.values()]) if fired else 0.0
            new_reasons.append(msgs)
        return sev, new_reasons


# ------------------------------------------------------------------ detector
class Detector:
    def __init__(self, seed=0, w_ml=0.9, n_estimators=200, svm_rows=2500, lof_rows=2500, cal_frac=0.3):
        self.seed, self.w_ml, self.n_est, self.svm_rows, self.lof_rows, self.cal_frac = seed, w_ml, n_estimators, svm_rows, lof_rows, cal_frac
        self.lr = None

    def fit(self, traces, cal_traces=None):
        """Train on NORMAL traces only. 30% are held back to calibrate every detector's scores into comparable tail probabilities
        (or pass cal_traces, e.g. normal traces from held-out tasks, to calibrate on data the models never saw)."""
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(traces))
        if cal_traces is None:
            n_cal = int(len(traces) * self.cal_frac)
            cal, fit = [traces[i] for i in order[:n_cal]], [traces[i] for i in order[n_cal:]]
        else:
            cal, fit = list(cal_traces), list(traces)
        self.profile = Profile().fit(fit)
        self.m, self.cal, self.stats = {}, {}, {}
        for role in self.profile.roles:
            Xf = np.vstack([self.profile.prefix_feats(role, t["events"])[0] for t in fit if t["role"] == role])
            Xc = np.vstack([self.profile.prefix_feats(role, t["events"])[0] for t in cal if t["role"] == role])
            sc = StandardScaler().fit(Xf)
            sub = lambda X, n: X[rng.choice(len(X), min(n, len(X)), replace=False)]
            self.m[role] = dict(sc=sc,
                                if_basic=IsolationForest(n_estimators=self.n_est, random_state=self.seed).fit(Xf[:, B_IDX]),
                                if_full=IsolationForest(n_estimators=self.n_est, random_state=self.seed).fit(Xf),
                                ocsvm=OneClassSVM(nu=0.02, gamma="scale").fit(sc.transform(sub(Xf, self.svm_rows))),
                                lof=LocalOutlierFactor(n_neighbors=35, novelty=True).fit(sc.transform(sub(Xf, self.lof_rows))))
            self.cal[role] = {k: np.sort(v) for k, v in self._raw(role, Xc).items()}
            self.stats[role] = (Xf.mean(0), Xf.std(0) + 1e-6)
        return self

    def _raw(self, role, X):
        m = self.m[role]
        Z = m["sc"].transform(X)
        return {"markov": X[:, I_SURMAX], "ngram": X[:, I_SUR3MAX], "if_basic": -m["if_basic"].score_samples(X[:, B_IDX]), "if_full": -m["if_full"].score_samples(X),
                "ocsvm": -m["ocsvm"].decision_function(Z), "lof": -m["lof"].score_samples(Z)}

    def _tail(self, role, key, raw):
        cal = self.cal[role][key]
        N = len(cal)
        p = (N - np.searchsorted(cal, raw, side="left") + 1) / (N + 1)
        return np.clip((-np.log10(p) - 1) / (np.log10(N + 1) - 1), 0, 1)

    def score_batch(self, role, evs_list):
        """Score many traces of one role at once. Returns one dict per trace: per-prefix arrays for every method + reasons."""
        feats = [self.profile.prefix_feats(role, e) for e in evs_list]
        X, offs = np.vstack([f[0] for f in feats]), np.cumsum([0] + [len(f[0]) for f in feats])
        raw = self._raw(role, X)
        tails = {k: self._tail(role, k, v) for k, v in raw.items()}
        out = []
        for i, evs in enumerate(evs_list):
            a, b = offs[i], offs[i + 1]
            rules, reasons = self.profile.rules(role, evs, feats[i][2])
            r = {k: v[a:b] for k, v in tails.items()}
            r["markov"] = np.maximum(r["markov"], r.pop("ngram"))       # sequence score = bigram OR trigram surprise
            r["rules"] = rules
            r["hybrid"] = 1 - (1 - rules) * (1 - self.w_ml * r["if_full"]) * (1 - self.w_ml * r["markov"]) * (1 - self.w_ml * r["ocsvm"])   # rules + 3 statistical views
            if self.lr is not None:
                r["stack"] = self.lr.predict_proba(np.column_stack([r[k] for k in ("rules", "if_full", "markov", "ocsvm", "lof")]))[:, 1]
            r.update(reasons=reasons, X=X[a:b], sur=feats[i][1])
            out.append(r)
        return out

    def score_traces(self, traces):
        out = [None] * len(traces)
        for role in self.profile.roles:
            ids = [i for i, t in enumerate(traces) if t["role"] == role]
            if ids:
                for i, r in zip(ids, self.score_batch(role, [traces[i]["events"] for i in ids])):
                    out[i] = r
        return out

    def adapt(self, role, evs):
        """Feedback loop from the methodology: confirmed-benign behaviour updates the profile so legitimate workflow changes stop alerting."""
        self.profile.update(role, evs)

    def fit_stack(self, scored, labels):
        """Optional supervised fusion learned on validation (seen attacks only) - used to test generalisation to unseen attacks."""
        Z = np.array([[s[k].max() for k in ("rules", "if_full", "markov", "ocsvm", "lof")] for s in scored])
        self.lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Z, labels)
        return self

    def explain(self, role, X_row, top=3):
        """SHAP attribution of the Isolation Forest score for one feature row (why is this trace unusual?)."""
        import shap
        if not hasattr(self, "_shap"):
            self._shap = {}
        if role not in self._shap:
            self._shap[role] = shap.TreeExplainer(self.m[role]["if_full"])
        v = self._shap[role].shap_values(X_row.reshape(1, -1))[0]
        order = np.argsort(v)[:top]                      # most negative = pushes the trace towards 'anomalous'
        return [(LABEL[ALL[i]], float(v[i]), float(X_row[i])) for i in order]
