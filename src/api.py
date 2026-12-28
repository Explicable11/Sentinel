"""Phase 3: REST API.  Run:  uvicorn api:app --app-dir agent_anomaly/src --port 8000"""
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from monitor import SentinelMonitor

app = FastAPI(title="Sentinel API", description="Runtime behavioural anomaly detection for AI agents")
_MON = None


def mon():
    global _MON
    if _MON is None:
        _MON = SentinelMonitor()
    return _MON


class StartReq(BaseModel):
    role: str
    session_id: Optional[str] = None


class EventReq(BaseModel):
    session_id: str
    tool: str
    resource: str
    arg_size: int = 0
    status: str = "ok"
    gap: Optional[float] = None


@app.get("/health")
def health():
    m = mon()
    return {"status": "ok", "roles": sorted(m.engine.prof), "alert_threshold": m.alert_thr, "block_threshold": m.block_thr}


@app.post("/session")
def start(req: StartReq):
    try:
        return {"session_id": mon().start(req.role, req.session_id)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/event")
def event(req: EventReq):
    if req.session_id not in mon().sessions:
        raise HTTPException(404, "unknown session")
    return mon().observe(req.session_id, req.tool, req.resource, req.arg_size, req.status, req.gap)


@app.get("/session/{sid}")
def summary(sid: str):
    if sid not in mon().sessions:
        raise HTTPException(404, "unknown session")
    return mon().summary(sid)


@app.post("/session/{sid}/confirm_benign")
def confirm(sid: str):
    if sid not in mon().sessions:
        raise HTTPException(404, "unknown session")
    return {"profile_updated_with_steps": mon().confirm_benign(sid)}
