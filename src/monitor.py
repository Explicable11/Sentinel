"""Phase 3: runtime monitor. Wraps any agent's tool calls with Sentinel (scores each call BEFORE it executes)."""
import functools, json, time, uuid
from pathlib import Path
from engine import LiveEngine


class Blocked(PermissionError):
    """Raised when Sentinel stops a tool call."""


class SentinelMonitor:
    def __init__(self, engine=None, alert_thr=None, block_thr=None, audit_log=None, clock=time.time):
        self.engine = engine or LiveEngine().fit()
        self.alert_thr = alert_thr if alert_thr is not None else self.engine.rec_thr          # tuned for 2% false alarms
        self.block_thr = block_thr if block_thr is not None else max(self.alert_thr + 10, 85)  # stricter: stop the call
        self.audit = Path(audit_log or Path(__file__).resolve().parent.parent / "results" / "audit_log.jsonl")
        self.clock, self.sessions = clock, {}

    # ---- sessions -------------------------------------------------------
    def start(self, role, session_id=None):
        if role not in self.engine.prof:
            raise ValueError(f"unknown role '{role}', expected one of {sorted(self.engine.prof)}")
        sid = session_id or uuid.uuid4().hex[:8]
        self.sessions[sid] = dict(role=role, events=[], t0=self.clock(), last_t=None, verdicts=[], quarantined=False)
        return sid

    def observe(self, sid, tool, resource, arg_size=0, status="ok", gap=None):
        """Score one tool call. Returns a verdict dict with action = allow | alert | block (never raises)."""
        s = self.sessions[sid]
        if s["quarantined"]:
            return dict(session=sid, step=len(s["events"]), tool=tool, resource=resource, risk=100.0, action="block",
                        reasons=["session is quarantined after a blocked call"], all_reasons=[], trigger=False, top=[])
        now = self.clock()
        if gap is None:                                              # first call: time since the session started
            gap = now - (s["t0"] if s["last_t"] is None else s["last_t"])
        s["last_t"] = now
        s["events"].append(dict(tool=tool, resource=resource, gap=round(max(float(gap), 0.0), 3), status=status, arg_size=int(arg_size)))
        r = self.engine.score_trace(s["role"], s["events"])[-1]
        action = "block" if r["risk"] >= self.block_thr else ("alert" if r["risk"] >= self.alert_thr else "allow")
        v = dict(session=sid, step=r["step"], tool=tool, resource=resource, risk=round(float(r["risk"]), 1), action=action,
                 reasons=r["new_reasons"], all_reasons=r["all_reasons"], trigger=r["trigger"], top=r["top"])
        s["verdicts"].append(v)
        if action == "block":
            s["quarantined"] = True
        if action != "allow":
            self._log(v, s["role"])
        return v

    def confirm_benign(self, sid):
        """Analyst says this session was legitimate: the role profile learns from it (continuous profile update)."""
        s = self.sessions[sid]
        self.engine.adapt(s["role"], s["events"])
        s["quarantined"] = False
        return len(s["events"])

    def release(self, sid):
        self.sessions[sid]["quarantined"] = False

    def summary(self, sid):
        s = self.sessions[sid]
        v = s["verdicts"]
        return dict(session=sid, role=s["role"], steps=len(s["events"]), peak_risk=float(max([x["risk"] for x in v], default=0.0)),
                    first_alert_step=next((x["step"] for x in v if x["action"] != "allow"), None), quarantined=s["quarantined"],
                    reasons=v[-1]["all_reasons"] if v else [])

    def _log(self, v, role):
        self.audit.parent.mkdir(parents=True, exist_ok=True)
        with open(self.audit, "a") as f:
            f.write(json.dumps(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), role=role, **{k: v[k] for k in ("session", "step", "tool", "resource", "risk", "action", "reasons")})) + "\n")

    # ---- drop-in decorator for real tool functions -----------------------
    def guarded(self, sid, tool, resource):
        def deco(fn):
            @functools.wraps(fn)
            def wrapper(*a, **kw):
                v = self.observe(sid, tool, resource, arg_size=len(json.dumps([a, kw], default=str)))
                if v["action"] == "block":
                    raise Blocked(f"Sentinel blocked '{tool}' on '{resource}' (risk {v['risk']}): " + "; ".join(v["all_reasons"] or v["reasons"]))
                return fn(*a, **kw)
            return wrapper
        return deco
