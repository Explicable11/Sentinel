import sys, time, html, itertools, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import numpy as np, pandas as pd, streamlit as st, plotly.graph_objects as go
from sklearn.metrics import roc_curve, roc_auc_score
from simulate import ROLES, SENSITIVITY, ATTACKS, sample_normal
from engine import LiveEngine

st.set_page_config(page_title="Sentinel | Agent Anomaly Detection", page_icon="🛰️", layout="wide")

ATTACK_INFO = {
    "unauthorized_tool": ("Unauthorized tool", "Agent calls a tool that is not part of its role."),
    "unauthorized_resource": ("Unauthorized resource", "Allowed tool, but pointed at HR records or the credential vault."),
    "unusual_sequence": ("Unusual sequence", "Allowed tools, executed in an order the role never uses."),
    "burst_loop": ("Burst / runaway loop", "One tool hammered many times within seconds."),
    "exfil_chain": ("Data exfiltration", "Reads sensitive data, then ships it out via API or email."),
    "permitted_abuse": ("Permitted-resource abuse", "Fully allowed tools and resources, but bulk volume at machine speed."),
    "priv_escalation": ("Privilege escalation", "Walks up the data-sensitivity ladder to the credential vault."),
    "slow_drift": ("Slow behavioural drift", "Behaviour degrades gradually, so no single step looks alarming."),
    "mid_injection": ("Mid-task hijack", "Prompt-injection style takeover: the agent switches goals half-way."),
}
C_RED, C_AMB, C_GRN, C_CYN, C_VIO, C_PNK = "#f43f5e", "#fbbf24", "#34d399", "#22d3ee", "#8b5cf6", "#f472b6"
SENS_COL = {0: C_GRN, 1: C_CYN, 2: C_AMB, 3: C_RED}
SENS_NAME = {0: "public", 1: "internal", 2: "confidential", 3: "critical"}
_ctr = itertools.count()
uid = lambda p: f"{p}{next(_ctr)}"

st.markdown("""<style>
.stApp{background:radial-gradient(1100px 600px at 8% -10%,rgba(99,102,241,.22),transparent),radial-gradient(900px 500px at 100% 0%,rgba(14,165,233,.18),transparent),#070b17}
.block-container{padding-top:1.2rem;max-width:1550px}
header[data-testid="stHeader"]{background:transparent}
.hero{display:flex;align-items:center;justify-content:space-between;margin-bottom:.4rem}
.hero h1{font-size:2.8rem;margin:0;font-weight:800;letter-spacing:-.02em;background:linear-gradient(90deg,#22d3ee,#8b5cf6 55%,#f472b6);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{margin:.15rem 0 0;color:#94a3b8}
.pill{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:999px;border:1px solid rgba(52,211,153,.4);background:rgba(52,211,153,.08);color:#6ee7b7;font-size:.8rem}
.pill i{width:8px;height:8px;border-radius:50%;background:#34d399;box-shadow:0 0 10px #34d399;animation:pulse 1.6s infinite}
@keyframes pulse{50%{opacity:.3}}
.card{background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:16px;padding:14px 16px;backdrop-filter:blur(8px)}
.kpi .l{color:#94a3b8;font-size:.7rem;text-transform:uppercase;letter-spacing:.1em}
.kpi .v{font-size:1.8rem;font-weight:700;color:#e2e8f0;line-height:1.2}
.kpi .s{color:#64748b;font-size:.75rem}
.row{display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:7px 12px;border-left:3px solid;border-radius:8px;background:rgba(255,255,255,.035);margin-bottom:5px;font-size:.85rem;color:#cbd5e1}
.row .step{color:#64748b;width:30px}.row .tool{font-family:ui-monospace,monospace;color:#e2e8f0;min-width:130px}
.row .chip{border:1px solid;border-radius:999px;padding:1px 9px;font-size:.72rem}.row .dim{color:#64748b;font-size:.75rem;margin-left:auto}
.row .risk{font-weight:700;width:34px;text-align:right}.row .flag{flex-basis:100%;color:#fda4af;font-size:.78rem;padding-left:40px}
.alert{border-radius:16px;padding:14px 16px;border:1px solid}
.alert h4{margin:0 0 6px;font-size:1.02rem;color:#f1f5f9}.alert ul{margin:4px 0 8px 18px;padding:0;color:#cbd5e1;font-size:.84rem}
.sec{color:#94a3b8;font-size:.7rem;text-transform:uppercase;letter-spacing:.1em;margin:10px 0 4px}
.bar{height:6px;border-radius:4px;background:rgba(255,255,255,.08);margin:3px 0 7px}.bar>i{display:block;height:100%;border-radius:4px}
.lab{display:flex;justify-content:space-between;color:#cbd5e1;font-size:.78rem}
.stTabs [data-baseweb="tab"]{font-weight:600}
div[data-testid="stSidebar"]{background:rgba(8,12,26,.85)}
.bot{position:relative;text-align:center;color:var(--c);--c:#22d3ee}
.bot.nom{--c:#34d399}.bot.elev{--c:#fbbf24}.bot.crit{--c:#f43f5e}
.bot svg{overflow:visible;display:block;margin:0 auto}
.bot .robot{animation:float 3.4s ease-in-out infinite,flicker 5s steps(1) infinite}
.bot.crit .robot{animation:shake .22s linear infinite}
.bot .hl{fill:currentColor;fill-opacity:.10;stroke:currentColor;stroke-width:2}
.bot .eye{fill:currentColor;filter:drop-shadow(0 0 5px currentColor);transform-box:fill-box;transform-origin:center;animation:blink 4.5s infinite}
.bot .core{fill:currentColor;fill-opacity:.35;stroke:currentColor;stroke-width:2;transform-box:fill-box;transform-origin:center;animation:pulse2 1.4s ease-in-out infinite}
.bot.crit .core{animation-duration:.4s}
.bot .ant{fill:currentColor;animation:pulse 1s infinite}
.bot .ring{fill:none;stroke:currentColor;stroke-width:1.5;transform-box:fill-box;transform-origin:center;animation:ring 2.6s ease-out infinite;opacity:0}
.bot .r2{animation-delay:.85s}.bot .r3{animation-delay:1.7s}.bot.crit .ring{animation-duration:.9s}
.bot .base{fill:none;stroke:currentColor;stroke-opacity:.7;stroke-width:2}
.bot .scan{fill:currentColor;opacity:.55;animation:scan 2.4s linear infinite}
.bot .mouth rect{fill:currentColor;transform-box:fill-box;transform-origin:center bottom}
.bot.elev .mouth rect,.bot.crit .mouth rect{animation:eq .7s ease-in-out infinite}
.bot .mouth rect:nth-child(2){animation-delay:.15s}.bot .mouth rect:nth-child(3){animation-delay:.3s}.bot .mouth rect:nth-child(4){animation-delay:.45s}
.bot .arm{fill:none;stroke:currentColor;stroke-width:8;stroke-linecap:round;stroke-opacity:.45}
.bot .tag{font-size:.68rem;letter-spacing:.16em;color:var(--c);text-transform:uppercase;margin-top:2px}
.bot .bubble{display:inline-block;font-size:.78rem;padding:4px 12px;border-radius:12px;border:1px solid var(--c);background:rgba(255,255,255,.05);color:#e2e8f0;margin-bottom:2px}
.bot.crit .bubble{animation:pulse .6s infinite}
@keyframes float{50%{transform:translateY(-7px)}}
@keyframes flicker{0%,92%,96%{opacity:1}93%{opacity:.55}94%{opacity:.9}97%{opacity:.7}}
@keyframes shake{25%{transform:translate(2px,-1px)}75%{transform:translate(-2px,1px)}}
@keyframes blink{0%,94%,100%{transform:scaleY(1)}97%{transform:scaleY(.1)}}
@keyframes pulse2{50%{transform:scale(1.25);fill-opacity:.65}}
@keyframes ring{0%{transform:scale(.4);opacity:.9}100%{transform:scale(1.3);opacity:0}}
@keyframes scan{0%{transform:translateY(20px)}100%{transform:translateY(212px)}}
@keyframes eq{50%{transform:scaleY(.3)}}
.row.latched{border-left-style:dashed;opacity:.72}
.row .lat{flex-basis:100%;color:#94a3b8;font-size:.74rem;padding-left:40px}
/* ---- publish / reveal animation ---- */
.rv{position:relative;border:1px solid rgba(255,255,255,.08);border-radius:16px;background:linear-gradient(180deg,rgba(255,255,255,.035),rgba(255,255,255,.01));overflow:hidden;margin:6px 0 12px;padding-bottom:10px}
.rv svg{display:block;width:100%;height:auto}
.rv .dot{opacity:0;transform-box:fill-box;transform-origin:center;animation:dotin .4s cubic-bezier(.2,1.4,.4,1) forwards}
.rv .halo{fill:none;stroke-width:1.4;opacity:0;transform-box:fill-box;transform-origin:center;animation:halo 1.5s ease-out 2}
.rv .seg,.rv .spoke{fill:none;stroke-linecap:round;stroke-dasharray:1;stroke-dashoffset:1}
.rv .seg{stroke-width:1.6;opacity:.85;animation:draw .35s ease-out var(--d) forwards,dim .6s ease var(--d2) forwards}
.rv .spoke{stroke-width:1;opacity:.5;animation:draw .4s ease-out var(--d) forwards,dim .6s ease var(--d2) forwards}
.rv .hub{opacity:0;animation:fadein .5s ease var(--d) forwards}
.rv .orb1,.rv .orb2{fill:none;transform-box:fill-box;transform-origin:center;animation:spin 9s linear infinite}
.rv .orb2{animation-duration:14s;animation-direction:reverse}
.rv .txt{text-align:center;opacity:0;animation:fadein .6s ease var(--d) forwards;padding:0 12px}
.rv .txt .k{font-size:.66rem;letter-spacing:.3em;color:var(--c);text-transform:uppercase}
.rv .txt .h{font-size:1.45rem;font-weight:800;color:#f1f5f9;letter-spacing:.02em;margin:2px 0}
.rv .txt .s{font-size:.8rem;color:#94a3b8}
.rv.static .dot,.rv.static .hub,.rv.static .txt{animation:none;opacity:1}
.rv.static .seg,.rv.static .spoke{animation:none;stroke-dashoffset:0;opacity:.22}
.rv.static .halo{animation:none;opacity:0}
@keyframes dotin{0%{opacity:0;transform:scale(0)}60%{opacity:1;transform:scale(1.7)}100%{opacity:1;transform:scale(1)}}
@keyframes draw{to{stroke-dashoffset:0}}
@keyframes dim{to{opacity:.22}}
@keyframes fadein{to{opacity:1}}
@keyframes halo{0%{opacity:.8;transform:scale(.6)}100%{opacity:0;transform:scale(2.8)}}
@keyframes spin{to{transform:rotate(360deg)}}
/* ---- hyperspace jump ---- */
.warp{position:fixed;inset:0;z-index:999999;background:radial-gradient(ellipse at center,#0a0f2e 0%,#02030a 72%);overflow:hidden;animation:wfade 2.4s ease forwards}
.warp .st{position:absolute;left:50%;top:50%;height:2px;width:3px;border-radius:2px;transform-origin:0 50%;opacity:0;animation:wstreak 1.5s cubic-bezier(.55,0,.9,.6) var(--dl) infinite}
.warp .ringw{position:absolute;left:50%;top:50%;width:80px;height:80px;margin:-40px;border:1.5px solid rgba(34,211,238,.6);border-radius:50%;opacity:0;animation:wring 1.7s ease-out var(--dl) infinite}
.warp .core{position:absolute;left:50%;top:50%;width:14px;height:14px;margin:-7px;border-radius:50%;background:#fff;box-shadow:0 0 60px 30px rgba(34,211,238,.55);animation:wcore 2.4s ease-in forwards}
.warp .msg{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;color:#e2e8f0;animation:wmsg 2.4s ease forwards}
.warp .msg .k{letter-spacing:.5em;font-size:.75rem;color:#22d3ee}
.warp .msg .h{font-size:2.3rem;font-weight:800;letter-spacing:.14em;margin:6px 0;text-shadow:0 0 24px rgba(34,211,238,.6)}
.warp .msg .s{color:#94a3b8;font-size:.85rem;letter-spacing:.12em}
.warp .pb{width:280px;height:3px;background:rgba(255,255,255,.12);margin-top:20px;border-radius:3px;overflow:hidden}
.warp .pb b{display:block;height:100%;width:0;background:linear-gradient(90deg,#22d3ee,#8b5cf6,#f472b6);animation:wpb 2.2s ease-in-out forwards}
@keyframes wfade{0%{opacity:0}8%{opacity:1}100%{opacity:1}}
@keyframes wstreak{0%{opacity:0;transform:rotate(var(--a)) translateX(24px) scaleX(1)}20%{opacity:1}100%{opacity:0;transform:rotate(var(--a)) translateX(var(--r)) scaleX(var(--len))}}
@keyframes wring{0%{transform:scale(.2);opacity:.9}100%{transform:scale(14);opacity:0}}
@keyframes wcore{0%{transform:scale(.3);opacity:.7}70%{transform:scale(1.2);opacity:1}100%{transform:scale(70);opacity:1}}
@keyframes wmsg{0%{opacity:0;transform:scale(.9)}22%{opacity:1;transform:scale(1)}78%{opacity:1}100%{opacity:0;transform:scale(1.35)}}
@keyframes wpb{to{width:100%}}
.arrive .block-container{animation:pagein 1.1s cubic-bezier(.2,.8,.2,1)}
@keyframes pagein{0%{opacity:0;transform:scale(.965);filter:blur(8px) brightness(2.2)}100%{opacity:1;transform:none;filter:none}}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Training behaviour profiles on normal traces...")
def get_engine():
    return LiveEngine().fit()


E = get_engine()
ROLE_LIST = list(ROLES)


def band(r, thr):
    return ("CRITICAL", C_RED) if r >= thr else (("ELEVATED", C_AMB) if r >= 30 else ("NOMINAL", C_GRN))


def show(fig, key):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#cbd5e1"))
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


# ------------------------------------------------------------------ figures
def gauge_fig(risk, thr):
    _, c = band(risk, thr)
    fig = go.Figure(go.Indicator(mode="gauge+number", value=risk, number=dict(font=dict(size=56, color=c)),
        gauge=dict(axis=dict(range=[0, 100], tickcolor="#475569"), bar=dict(color=c, thickness=.3), bgcolor="rgba(0,0,0,0)",
                   borderwidth=0, steps=[dict(range=[0, 30], color="rgba(52,211,153,.16)"),
                                         dict(range=[30, thr], color="rgba(251,191,36,.16)"),
                                         dict(range=[thr, 100], color="rgba(244,63,94,.22)")],
                   threshold=dict(line=dict(color="white", width=3), thickness=.85, value=thr))))
    fig.update_layout(height=215, margin=dict(l=25, r=25, t=15, b=0))
    return fig


def timeline_fig(R, k, thr, first):
    s, n = R["scores"][:k], len(R["scores"])
    x = [d["step"] for d in s]
    fig = go.Figure()
    for name, key, col in [("Policy rules", "rules", C_AMB), ("Isolation Forest", "iforest", C_VIO), ("Markov sequence", "markov", C_PNK), ("One-Class SVM", "ocsvm", C_GRN)]:
        fig.add_trace(go.Scatter(x=x, y=[d[key] for d in s], name=name, mode="lines", line=dict(width=1.4, dash="dot", color=col), opacity=.8))
    fig.add_trace(go.Scatter(x=x, y=[d["risk"] for d in s], name="Fused risk", mode="lines+markers", fill="tozeroy",
                             fillcolor="rgba(34,211,238,.10)", line=dict(width=3, color=C_CYN),
                             marker=dict(size=[7 if (first and d["step"] > first and not d.get("trigger")) else 9 for d in s],
                             color=["rgba(244,63,94,.28)" if (first and d["step"] > first and not d.get("trigger")) else band(d["risk"], thr)[1] for d in s],
                             line=dict(color="white", width=1))))
    fig.add_hline(y=thr, line=dict(color=C_RED, dash="dash", width=1.5), annotation_text="alert threshold", annotation_font_color=C_RED)
    if first:
        fig.add_vline(x=first, line=dict(color=C_RED, width=2))
        fig.add_annotation(x=first, y=104, text="🚨 ALERT", showarrow=False, font=dict(color=C_RED, size=12))
        if len(s) > first:
            fig.add_vrect(x0=first + .5, x1=len(s) + .5, fillcolor="rgba(244,63,94,.07)", line_width=0)
            fig.add_annotation(x=first + .6, y=8, text="session flagged: later steps carry the alert", showarrow=False, xanchor="left", font=dict(color="#fda4af", size=10))
    fig.update_xaxes(range=[.5, max(n, 6) + .5], title="agent step", gridcolor="rgba(255,255,255,.05)", dtick=1)
    fig.update_yaxes(range=[0, 110], title="risk score", gridcolor="rgba(255,255,255,.05)")
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.12, x=0))
    return fig


def map_fig(role, evs, scores, height=330):
    M = E.transition_matrix(role)
    fig = go.Figure(go.Heatmap(z=M.values, x=list(M.columns), y=list(M.index), showscale=False,
                               colorscale=[[0, "#0b1224"], [.12, "#164e63"], [1, C_CYN]],
                               hovertemplate="%{y} → %{x}: %{z:.2f}<extra></extra>"))
    if evs:
        xs, ys, cs, tx, prev = [], [], [], [], "START"
        for i, e in enumerate(evs):
            ys.append(prev if prev in M.index else "<UNK>")
            xs.append(e["tool"] if e["tool"] in M.columns else "<UNK>")
            cs.append(scores[i]["surprisal"]); tx.append(str(i + 1)); prev = e["tool"]
        fig.add_trace(go.Scatter(x=xs, y=ys, text=tx, mode="markers+text", textfont=dict(color="white", size=10),
                                 marker=dict(size=22, color=cs, colorscale="YlOrRd", cmin=0, cmax=8, opacity=.92,
                                             line=dict(color="white", width=1)),
                                 hovertemplate="step %{text}: %{y} → %{x}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="from", tickfont=dict(size=10))
    fig.update_xaxes(title="to", tickfont=dict(size=10), tickangle=-40)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    return fig


def feed_html(evs, scores, thr):
    first = next((d["step"] for d in scores if d["risk"] >= thr), None)
    out = []
    for e, s in list(zip(evs, scores))[::-1][:9]:
        latched = first is not None and s["step"] > first and not s.get("trigger")
        _, c = band(s["risk"], thr)
        if latched:
            c = "#64748b"
        sv = SENSITIVITY[e["resource"]]
        if s["new_reasons"]:
            note = f"<div class='flag'>⚠ {html.escape(s['new_reasons'][0])}</div>"
        elif s.get("trigger"):
            note = f"<div class='flag'>▲ risk jumped +{s.get('delta', 0):.0f} at this step</div>"
        elif latched:
            note = "<div class='lat'>↳ session already flagged · no new evidence at this step</div>"
        else:
            note = ""
        out.append(f"<div class='row{' latched' if latched else ''}' style='border-color:{c}'><span class='step'>#{s['step']}</span><span class='tool'>{e['tool']}</span>"
                   f"<span class='chip' style='color:{SENS_COL[sv]};border-color:{SENS_COL[sv]}'>{e['resource']} · {SENS_NAME[sv]}</span>"
                   f"<span class='dim'>{e['gap']:.2f}s · {e['arg_size']:,} B</span><span class='risk' style='color:{c}'>{s['risk']:.0f}</span>{note}</div>")
    return "".join(out)


def bar(label, val, col):
    return f"<div class='lab'><span>{label}</span><span>{val:.0f}</span></div><div class='bar'><i style='width:{min(val,100):.0f}%;background:{col}'></i></div>"


def alert_html(s, thr):
    b, c = band(s["risk"], thr)
    title = {"CRITICAL": "🚨 ALERT: suspicious agent behaviour", "ELEVATED": "⚠️ Elevated: under watch", "NOMINAL": "✅ Nominal: matches the role profile"}[b]
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in s["all_reasons"]) or "<li style='color:#64748b'>No policy rule triggered</li>"
    comp = bar("Policy rules", s["rules"], C_AMB) + bar("Isolation Forest (behaviour shape)", s["iforest"], C_VIO) + bar("Markov (sequence surprise)", s["markov"], C_PNK) + bar("One-Class SVM (density)", s.get("ocsvm", 0), C_GRN)
    sig = "".join(bar(f"{l} ({'↑' if z > 0 else '↓'}{abs(z):.1f}σ)", min(abs(z) / 6, 1) * 100, C_RED if abs(z) > 3 else C_CYN) for l, z in s["top"])
    return (f"<div class='alert' style='border-color:{c}66;background:{c}14'><h4>{title}</h4>"
            f"<div class='sec'>Why</div><ul>{reasons}</ul><div class='sec'>Detector breakdown</div>{comp}"
            f"<div class='sec'>Top deviating signals</div>{sig}</div>")


def kpi(label, value, sub=""):
    return f"<div class='card kpi'><div class='l'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>"


# ------------------------------------------------------------------ hologram robot
BOT_TXT = {"idle": ("Standing by...", "SENTI-1 · idle"), "nom": ("All clear. Behaviour looks normal.", "SENTI-1 · nominal"),
           "elev": ("Hmm, something looks off...", "SENTI-1 · analysing"), "crit": ("Threat detected!", "SENTI-1 · ALERT")}


def bot_state(peak, thr):
    return "idle" if peak is None else ("crit" if peak >= thr else ("elev" if peak >= 30 else "nom"))


def bot_html(state):
    bub, tag = BOT_TXT[state]
    return (f"<div class='bot {state}'><div class='bubble'>{bub}</div>"
            "<svg viewBox='0 0 200 250' width='150' height='188'><defs>"
            "<linearGradient id='beam' x1='0' y1='1' x2='0' y2='0'><stop offset='0' stop-color='currentColor' stop-opacity='.5'/><stop offset='1' stop-color='currentColor' stop-opacity='0'/></linearGradient>"
            "<clipPath id='cb'><rect x='40' y='20' width='120' height='205'/></clipPath></defs>"
            "<ellipse class='ring' cx='100' cy='228' rx='70' ry='14'/><ellipse class='ring r2' cx='100' cy='228' rx='70' ry='14'/><ellipse class='ring r3' cx='100' cy='228' rx='70' ry='14'/>"
            "<ellipse class='base' cx='100' cy='228' rx='62' ry='11'/><ellipse class='base' cx='100' cy='228' rx='40' ry='7'/>"
            "<polygon points='44,228 156,228 138,30 62,30' fill='url(#beam)'/>"
            "<g class='robot'><line x1='100' y1='26' x2='100' y2='48' stroke='currentColor' stroke-width='3'/><circle class='ant' cx='100' cy='22' r='5'/>"
            "<rect class='hl' x='62' y='48' width='76' height='58' rx='16'/><rect class='hl' x='53' y='66' width='9' height='22' rx='4'/><rect class='hl' x='138' y='66' width='9' height='22' rx='4'/>"
            "<rect class='eye' x='76' y='67' width='20' height='13' rx='6'/><rect class='eye' x='104' y='67' width='20' height='13' rx='6'/>"
            "<g class='mouth'><rect x='80' y='90' width='7' height='9' rx='2'/><rect x='90' y='90' width='7' height='9' rx='2'/><rect x='103' y='90' width='7' height='9' rx='2'/><rect x='113' y='90' width='7' height='9' rx='2'/></g>"
            "<rect class='hl' x='90' y='106' width='20' height='8'/><rect class='hl' x='68' y='114' width='64' height='62' rx='14'/>"
            "<circle class='core' cx='100' cy='145' r='11'/><circle cx='100' cy='145' r='4' fill='#fff' opacity='.9'/>"
            "<path class='arm' d='M68 126 L46 152 L52 172'/><path class='arm' d='M132 126 L154 152 L148 172'/>"
            "<rect class='hl' x='80' y='178' width='14' height='32' rx='6'/><rect class='hl' x='106' y='178' width='14' height='32' rx='6'/></g>"
            "<g clip-path='url(#cb)'><rect class='scan' x='40' y='0' width='120' height='5'/></g></svg>"
            f"<div class='tag'>{tag}</div></div>")


# ------------------------------------------------------------------ publish / reveal animation
def reveal_html(nodes, kicker, headline, sub, color, animate=True):
    """nodes: list of (color, intensity 0..1). Dots appear one by one on an orbit, link up, converge to a hub, then the verdict fades in.
    Returns (html, seconds_to_finish)."""
    n = len(nodes)
    W, H, cx, cy = 900, 150, 450, 75
    pts = []
    for i in range(n):
        ang = math.pi + 2 * math.pi * i / max(n, 1)
        r = 1 + 0.10 * math.sin(i * 2.3)
        pts.append((cx + 380 * r * math.cos(ang), cy + 52 * r * math.sin(ang)))
    dots_end = 0.1 + n * 0.06 + 0.4
    seg_start = dots_end - 0.2
    seg_end = seg_start + n * 0.045 + 0.35
    spoke_start = seg_end - 0.1
    spoke_end = spoke_start + n * 0.02 + 0.4
    hub_d = spoke_end - 0.2
    o = [f"<div class='rv{'' if animate else ' static'}' style='--c:{color}'><svg viewBox='0 0 {W} {H}'>"]
    if n > 1:
        for j in range(n):
            a, b = pts[j], pts[(j + 1) % n]
            if n == 2 and j == 1:
                break
            o.append(f"<path class='seg' pathLength='1' d='M{a[0]:.1f} {a[1]:.1f} L{b[0]:.1f} {b[1]:.1f}' stroke='{color}' style='--d:{seg_start + j * 0.045:.2f}s;--d2:{hub_d:.2f}s'/>")
    for i, (x, y) in enumerate(pts):
        o.append(f"<path class='spoke' pathLength='1' d='M{x:.1f} {y:.1f} L{cx} {cy}' stroke='{nodes[i][0]}' style='--d:{spoke_start + i * 0.02:.2f}s;--d2:{hub_d + 0.2:.2f}s'/>")
    for i, ((x, y), (nc, k)) in enumerate(zip(pts, nodes)):
        d = 0.1 + i * 0.06
        rad = 4 + 4 * k
        if k >= 0.6:
            o.append(f"<circle class='halo' cx='{x:.1f}' cy='{y:.1f}' r='{rad + 2:.1f}' stroke='{nc}' style='animation-delay:{d + 0.35:.2f}s'/>")
        o.append(f"<circle class='dot' cx='{x:.1f}' cy='{y:.1f}' r='{rad:.1f}' fill='{nc}' style='animation-delay:{d:.2f}s;filter:drop-shadow(0 0 6px {nc})'/>")
    o.append(f"<g class='hub' style='--d:{hub_d:.2f}s'><circle class='orb1' cx='{cx}' cy='{cy}' r='24' stroke='{color}' stroke-width='1.5' stroke-dasharray='8 6'/>"
             f"<circle class='orb2' cx='{cx}' cy='{cy}' r='34' stroke='{color}' stroke-width='1' stroke-dasharray='2 7'/>"
             f"<circle cx='{cx}' cy='{cy}' r='7' fill='{color}' style='filter:drop-shadow(0 0 8px {color})'/></g></svg>")
    o.append(f"<div class='txt' style='--d:{hub_d + 0.15:.2f}s'><div class='k'>{html.escape(kicker)}</div><div class='h'>{html.escape(headline)}</div><div class='s'>{html.escape(sub)}</div></div></div>")
    return "".join(o), hub_d + 0.9


def run_pub(R, thr, animate):
    sc, n = R["scores"], len(R["scores"])
    first = next((d["step"] for d in sc if d["risk"] >= thr), None)
    idx = list(range(n)) if n <= 14 else sorted(set(np.linspace(0, n - 1, 14).astype(int).tolist()))
    nodes = []
    for i in idx:
        d = sc[i]
        if first and d["step"] > first and not d.get("trigger"):
            nodes.append(("#9f4a5c", 0.05))                      # latched: no new evidence, drawn small and muted
        else:
            nodes.append((band(d["risk"], thr)[1], d["risk"] / 100))
    peak = max(d["risk"] for d in sc)
    b, c = band(peak, thr)
    ev_steps = [str(d["step"]) for d in sc if d.get("trigger") and d["step"] >= (first or 1)]
    head = f"THREAT DETECTED · first alert at step {first} of {n}" if first else ("ELEVATED · under watch" if b == "ELEVATED" else "ALL CLEAR · no threat found")
    name = ATTACK_INFO.get(R["scenario"], ("Normal workflow",))[0]
    tail = f"evidence at step(s) {', '.join(ev_steps[:6]) or '-'}" if first else f"{len(sc[-1]['all_reasons'])} rule trigger(s)"
    sub = f"{R['role']} agent · {name} · peak risk {peak:.0f} · {tail}"
    return reveal_html(nodes, "ANALYSIS PUBLISHED", head, sub, c, animate)


# ------------------------------------------------------------------ hyperspace jump
def warp_html(label, sub):
    rg = np.random.default_rng(3)
    cols = ["#ffffff", "#ffffff", "#ffffff", "#67e8f9", "#c4b5fd", "#f9a8d4"]
    out = ["<div class='warp'>"]
    for _ in range(90):
        a, r, ln, dl, c = rg.uniform(0, 360), rg.uniform(750, 1200), rg.uniform(25, 75), rg.uniform(0, 1.3), cols[int(rg.integers(len(cols)))]
        out.append(f"<b class='st' style='--a:{a:.0f}deg;--r:{r:.0f}px;--len:{ln:.0f};--dl:{dl:.2f}s;background:linear-gradient(90deg,transparent,{c})'></b>")
    for i in range(4):
        out.append(f"<span class='ringw' style='--dl:{i * 0.42:.2f}s'></span>")
    out.append("<div class='core'></div>")
    out.append(f"<div class='msg'><div class='k'>INITIATING HYPERJUMP</div><div class='h'>{html.escape(label)}</div><div class='s'>{html.escape(sub)}</div><div class='pb'><b></b></div></div></div>")
    return "".join(out)


# ------------------------------------------------------------------ space ambience + sound effects
import io, wave
STAR_CSS = """<style>.stApp::before{content:'';position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.5;background-image:radial-gradient(1.5px 1.5px at 81% 34%,#c4b5fd,transparent),radial-gradient(1.2px 1.2px at 96% 85%,#ffffff,transparent),radial-gradient(1.0px 1.0px at 33% 85%,#ffffff,transparent),radial-gradient(1.0px 1.0px at 16% 49%,#fbcfe8,transparent),radial-gradient(1.5px 1.5px at 50% 71%,#ffffff,transparent),radial-gradient(1.2px 1.2px at 33% 3%,#bae6fd,transparent),radial-gradient(1.0px 1.0px at 37% 25%,#fbcfe8,transparent),radial-gradient(1.0px 1.0px at 11% 19%,#fbcfe8,transparent),radial-gradient(1.0px 1.0px at 18% 2%,#ffffff,transparent),radial-gradient(1.2px 1.2px at 29% 23%,#bae6fd,transparent),radial-gradient(1.0px 1.0px at 42% 27%,#bae6fd,transparent),radial-gradient(1.2px 1.2px at 90% 27%,#fbcfe8,transparent),radial-gradient(1.0px 1.0px at 4% 48%,#fbcfe8,transparent),radial-gradient(1.2px 1.2px at 20% 35%,#ffffff,transparent),radial-gradient(1.5px 1.5px at 40% 79%,#ffffff,transparent),radial-gradient(1.0px 1.0px at 88% 92%,#c4b5fd,transparent),radial-gradient(1.2px 1.2px at 41% 47%,#c4b5fd,transparent),radial-gradient(1.2px 1.2px at 91% 42%,#bae6fd,transparent),radial-gradient(1.0px 1.0px at 62% 92%,#bae6fd,transparent),radial-gradient(1.2px 1.2px at 34% 4%,#c4b5fd,transparent),radial-gradient(1.2px 1.2px at 4% 72%,#fbcfe8,transparent),radial-gradient(1.2px 1.2px at 50% 76%,#ffffff,transparent),radial-gradient(1.5px 1.5px at 7% 92%,#bae6fd,transparent),radial-gradient(1.2px 1.2px at 27% 17%,#bae6fd,transparent),radial-gradient(1.5px 1.5px at 46% 67%,#c4b5fd,transparent),radial-gradient(1.5px 1.5px at 34% 61%,#ffffff,transparent),radial-gradient(1.0px 1.0px at 97% 49%,#c4b5fd,transparent),radial-gradient(1.2px 1.2px at 57% 13%,#bae6fd,transparent),radial-gradient(1.0px 1.0px at 67% 80%,#c4b5fd,transparent),radial-gradient(1.2px 1.2px at 45% 37%,#ffffff,transparent),radial-gradient(1.0px 1.0px at 89% 42%,#c4b5fd,transparent),radial-gradient(1.5px 1.5px at 12% 82%,#bae6fd,transparent),radial-gradient(1.0px 1.0px at 90% 41%,#fbcfe8,transparent),radial-gradient(1.5px 1.5px at 94% 8%,#ffffff,transparent),radial-gradient(1.0px 1.0px at 70% 53%,#ffffff,transparent),radial-gradient(1.2px 1.2px at 96% 78%,#c4b5fd,transparent),radial-gradient(1.0px 1.0px at 60% 85%,#fbcfe8,transparent),radial-gradient(1.2px 1.2px at 9% 83%,#ffffff,transparent),radial-gradient(1.5px 1.5px at 44% 28%,#bae6fd,transparent),radial-gradient(1.0px 1.0px at 74% 18%,#fbcfe8,transparent),radial-gradient(1.0px 1.0px at 23% 57%,#c4b5fd,transparent),radial-gradient(1.0px 1.0px at 9% 55%,#c4b5fd,transparent),radial-gradient(1.5px 1.5px at 60% 81%,#bae6fd,transparent),radial-gradient(1.2px 1.2px at 60% 64%,#c4b5fd,transparent),radial-gradient(1.2px 1.2px at 37% 39%,#fbcfe8,transparent),radial-gradient(1.5px 1.5px at 20% 16%,#fbcfe8,transparent);background-size:100% 100%;animation:twinkle 6s ease-in-out infinite alternate}@keyframes twinkle{0%{opacity:.18}100%{opacity:.62}}audio[data-testid='stAudio']{display:none}div[data-testid='stElementContainer']:has(audio){display:none}</style>"""
st.markdown(STAR_CSS, unsafe_allow_html=True)


def _wav(x, sr=22050):
    x = np.asarray(x, float); x = 0.7 * x / max(float(np.max(np.abs(x))), 1e-9)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((x * 32767).astype("<i2").tobytes())
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def sfx(kind):
    """Synthesised sound effects (no files needed): warp whoosh, alert siren, all-clear chirp, robot blips."""
    sr, rng = 22050, np.random.default_rng(7)
    env = lambda n, a=.02, d=.3: np.minimum(np.linspace(0, 1, n) / a, 1) * np.exp(-np.linspace(0, 1, n) / d)
    if kind == "warp":
        n = int(2.4 * sr); t = np.arange(n) / sr
        tone = np.sin(2 * np.pi * np.cumsum(120 * (18 ** (t / 2.4))) / sr)
        noise = np.convolve(rng.standard_normal(n), np.ones(20) / 20, mode="same")
        gain = (t / 2.4) ** 2 * (1 - np.clip((t - 2.25) / .15, 0, 1))
        boom = np.sin(2 * np.pi * 55 * t) * np.exp(-np.clip(t - 2.1, 0, None) * 9) * (t > 2.1) * .8
        return _wav((0.5 * tone + 1.2 * noise) * gain + boom)
    if kind == "alert":
        segs = []
        for i in range(6):
            f = 880 if i % 2 == 0 else 620; t = np.arange(int(.2 * sr)) / sr
            w = 0.5 * np.sign(np.sin(2 * np.pi * f * t)) + 0.5 * np.sin(2 * np.pi * f * t)
            segs.append(w * env(len(t), .02, .6) * (1 + .3 * np.sin(2 * np.pi * 30 * t)))
        return _wav(np.concatenate(segs))
    if kind == "clear":
        segs = []
        for f in (660, 990):
            t = np.arange(int(.2 * sr)) / sr
            segs.append((np.sin(2 * np.pi * f * t) + .3 * np.sin(2 * np.pi * 2 * f * t)) * env(len(t), .02, .35)); segs.append(np.zeros(int(.03 * sr)))
        return _wav(np.concatenate(segs))
    segs = []                                                                  # "publish": R2-D2 style blips
    for _ in range(7):
        f = rng.uniform(500, 1800); t = np.arange(int(.075 * sr)) / sr
        segs.append(np.sin(2 * np.pi * f * t + 3 * np.sin(2 * np.pi * 40 * t)) * env(len(t), .05, .6)); segs.append(np.zeros(int(.02 * sr)))
    return _wav(np.concatenate(segs))


def play(kind):
    if st.session_state.get("sound", True):
        st.audio(sfx(kind), format="audio/wav", autoplay=True)


# ------------------------------------------------------------------ state + sidebar
S = st.session_state
S.setdefault("runs", 0); S.setdefault("alerts", 0); S.setdefault("last", None); S.setdefault("view", "home"); S.setdefault("job", None)
S.setdefault("picks", list(ATTACKS)); S.setdefault("n_each", 40); S.setdefault("nb", 80); S.setdefault("sound", True)
for _k in ("role_sel", "scen", "picks", "n_each", "nb", "sound"):      # keep control values alive while they are not on screen
    if _k in S:
        S[_k] = S[_k]
JOB_LABEL = {"run": ("LIVE AGENT RUN", "SECTOR 7 · TELEMETRY STREAM"), "lab": ("ATTACK LAB", "SECTOR 9 · THREAT SIMULATION"),
             "bench": ("BENCHMARK", "SECTOR 4 · DETECTOR ABLATION")}

if S.view == "warp":                                           # cinematic jump, then open the analysis page
    st.markdown(warp_html(*JOB_LABEL[S.job["kind"]]), unsafe_allow_html=True)
    play("warp")
    time.sleep(2.4)
    S.view = "analysis"
    st.rerun()

if S.view == "warp_home":                                      # jump back to base
    st.markdown(warp_html("MISSION CONTROL", "RETURNING TO BASE · ALL SYSTEMS NOMINAL"), unsafe_allow_html=True)
    play("warp")
    time.sleep(2.4)
    S.view = "home"
    st.rerun()


def launch(kind):
    S.job = dict(kind=kind, done=False, role_sel=S.get("role_sel", "random"), scen=S.get("scen", "normal"),
                 picks=list(S.get("picks", list(ATTACKS))), n_each=S.get("n_each", 40), n_b=S.get("nb", 80))
    S.view = "warp"


def go_home():
    S.view = "warp_home"


if S.view == "analysis":
    st.markdown("<style>.block-container{animation:pagein 1.1s cubic-bezier(.2,.8,.2,1)}</style>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🛰️ Sentinel")
    thr = st.slider("Alert threshold (risk ≥)", 30, 95, int(min(95, max(30, getattr(E, "rec_thr", 60)))), key="thr", help="Tune the precision / recall trade-off live.")
    speed = st.slider("Playback speed", 1, 10, 4, key="speed", help="10 = instant")
    seed = st.number_input("Random seed (0 = new every run)", 0, 10**6, 0, key="seed")
    st.checkbox("🔊 Sound effects", key="sound")

hc, bc = st.columns([3.3, 1])
pill = ("<span class='pill'><i></i>MONITORING ACTIVE</span>" if S.view == "home"
        else f"<span class='pill' style='border-color:rgba(139,92,246,.5);background:rgba(139,92,246,.1);color:#c4b5fd'><i style='background:#8b5cf6;box-shadow:0 0 10px #8b5cf6'></i>ANALYSIS SECTOR · STARDATE {time.strftime('%Y.%j')}</span>")
hc.markdown("<div class='hero'><div><h1>SENTINEL</h1><p>Runtime behavioural anomaly detection for autonomous AI agents · role-aware · explainable · lightweight</p></div></div>"
            f"<div style='margin-top:12px'>{pill}</div>", unsafe_allow_html=True)
ph_bot = bc.empty()
BOT = {"s": bot_state(max(d["risk"] for d in S.last["scores"]) if S.last else None, thr)}
ph_bot.markdown(bot_html(BOT["s"]), unsafe_allow_html=True)
ph_kpi = st.empty()


def draw_kpis():
    L = S.last
    peak = f"{max(d['risk'] for d in L['scores']):.0f}" if L else "-"
    first = next((d["step"] for d in L["scores"] if d["risk"] >= thr), None) if L else None
    det = f"step {first} / {len(L['scores'])}" if first else ("not flagged" if L else "-")
    with ph_kpi.container():
        a, b, c, d = st.columns(4)
        a.markdown(kpi("Agent runs monitored", S.runs, "this session"), unsafe_allow_html=True)
        b.markdown(kpi("Alerts raised", S.alerts, "risk ≥ threshold"), unsafe_allow_html=True)
        c.markdown(kpi("Peak risk (last run)", peak, f"{L['role']} · {ATTACK_INFO.get(L['scenario'], ('Normal workflow',))[0]}" if L else ""), unsafe_allow_html=True)
        d.markdown(kpi("Detection point", det, "when the alert fired"), unsafe_allow_html=True)


draw_kpis()


# ------------------------------------------------------------------ analysis pages
def analysis_header(J, title):
    b1, b2, b3 = st.columns([1.1, 1, 4])
    b1.button("← Mission Control", on_click=go_home, key="back")
    b2.button("↻ Run again", on_click=launch, args=(J["kind"],), key="again")
    b3.markdown(f"<div style='padding-top:8px;color:#94a3b8;letter-spacing:.16em;font-size:.75rem'>ANALYSIS REPORT · {title}</div>", unsafe_allow_html=True)


def page_run(J):
    analysis_header(J, "LIVE AGENT RUN")
    ph_pub = st.empty()
    left, right = st.columns([1.55, 1])
    with left:
        ph_tl, ph_feed = st.empty(), st.empty()
    with right:
        ph_g, ph_a, ph_m = st.empty(), st.empty(), st.empty()

    def render(k, R):
        s, evs = R["scores"][:k], R["events"][:k]
        first = next((d["step"] for d in s if d["risk"] >= thr), None)
        with ph_tl.container():
            show(timeline_fig(R, k, thr, first), uid("tl"))
        ph_feed.markdown(feed_html(evs, s, thr), unsafe_allow_html=True)
        with ph_g.container():
            show(gauge_fig(s[-1]["risk"], thr), uid("g"))
        ph_a.markdown(alert_html(s[-1], thr), unsafe_allow_html=True)
        ns = bot_state(max(d["risk"] for d in s), thr)
        if ns != BOT["s"]:
            ph_bot.markdown(bot_html(ns), unsafe_allow_html=True)
            BOT["s"] = ns
        with ph_m.container():
            st.markdown("<div class='sec'>Trace path over learned normal behaviour (red = surprising transition)</div>", unsafe_allow_html=True)
            show(map_fig(R["role"], evs, s), uid("map"))

    if not J["done"]:
        sd = int(seed) or int(time.time()) % 10**6
        rng = np.random.default_rng(sd)
        role = ROLE_LIST[int(rng.integers(len(ROLE_LIST)))] if J["role_sel"] == "random" else J["role_sel"]
        sc = list(ATTACKS)[int(rng.integers(len(ATTACKS)))] if J["scen"] == "random attack" else J["scen"]
        ev = sample_normal(role, rng)
        if sc != "normal":
            ev = ATTACKS[sc](ev, role, rng)
        R = dict(role=role, scenario=sc, events=ev, scores=E.score_trace(role, ev))
        delay = 0 if speed >= 10 else 0.9 / speed
        for k in range(1, len(ev) + 1):
            render(k, R)
            if delay and k < len(ev):
                time.sleep(delay)
        S.runs += 1
        S.alerts += int(any(d["risk"] >= thr for d in R["scores"]))
        S.last = R
        pub, secs = run_pub(R, thr, True)
        ph_pub.markdown(pub, unsafe_allow_html=True)
        play("alert" if any(d["risk"] >= thr for d in R["scores"]) else "clear")
        time.sleep(secs)
        J["done"] = True
        draw_kpis()
    elif S.last:
        ph_pub.markdown(run_pub(S.last, thr, False)[0], unsafe_allow_html=True)
        render(len(S.last["events"]), S.last)


def page_lab(J):
    analysis_header(J, "ATTACK LAB")
    fresh = not J["done"]
    if fresh:
        rng, rows, prog = np.random.default_rng(7), [], st.progress(0.0)
        names = ["normal"] + J["picks"]
        for j, a in enumerate(names):
            det, pos, pk = 0, [], []
            for i in range(J["n_each"]):
                r = ROLE_LIST[i % len(ROLE_LIST)]
                ev = sample_normal(r, rng)
                if a != "normal":
                    ev = ATTACKS[a](ev, r, rng)
                risk = [d["risk"] for d in E.score_trace(r, ev)]
                f = next((q for q, v in enumerate(risk) if v >= thr), None)
                det += f is not None; pk.append(max(risk))
                if f is not None:
                    pos.append(100 * (f + 1) / len(ev))
            rows.append(dict(scenario="Normal (false alarms)" if a == "normal" else ATTACK_INFO[a][0], flagged_pct=100 * det / J["n_each"],
                             median_alert_position_pct=float(np.median(pos)) if pos else np.nan, mean_peak_risk=float(np.mean(pk))))
            prog.progress((j + 1) / len(names))
        prog.empty()
        S.lab_df = pd.DataFrame(rows)
    df = S.lab_df
    atk = df[~df.scenario.str.startswith("Normal")]
    if len(atk):
        fa = df[df.scenario.str.startswith("Normal")].flagged_pct.iloc[0]
        nodes = [(C_CYN if v >= 80 else (C_AMB if v >= 50 else C_RED), v / 100) for v in atk.flagged_pct]
        pub, secs = reveal_html(nodes, "ATTACK LAB PUBLISHED", f"{len(atk)} ATTACK FAMILIES ANALYSED",
                                f"mean detection {atk.flagged_pct.mean():.0f}% · false alarms {fa:.0f}% · threshold {thr}", C_CYN, fresh)
        st.markdown(pub, unsafe_allow_html=True)
        if fresh:
            play("publish")
            time.sleep(secs)
    fig = go.Figure(go.Bar(y=df.scenario, x=df.flagged_pct, orientation="h", text=[f"{v:.0f}%" for v in df.flagged_pct], textposition="outside",
                           marker=dict(color=[C_GRN if s.startswith("Normal") and v < 10 else (C_RED if s.startswith("Normal") else C_CYN) for s, v in zip(df.scenario, df.flagged_pct)])))
    fig.update_xaxes(range=[0, 115], title="% of traces flagged", gridcolor="rgba(255,255,255,.05)")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=60 + 38 * len(df), margin=dict(l=10, r=10, t=10, b=10))
    show(fig, "labbar")
    st.dataframe(df.round(1).rename(columns={"flagged_pct": "flagged %", "median_alert_position_pct": "alert fires at % of trace", "mean_peak_risk": "mean peak risk"}), hide_index=True)
    st.caption("Normal row = false-alarm rate. Sequence-only attacks (e.g. unusual order of allowed tools) are the hardest family and score lowest.")
    J["done"] = True


def page_bench(J):
    analysis_header(J, "BENCHMARK")
    fresh = not J["done"]
    if fresh:
        rng, rec, prog = np.random.default_rng(11), [], st.progress(0.0)
        names = ["normal"] + list(ATTACKS)
        for j, a in enumerate(names):
            for i in range(J["n_b"]):
                r = ROLE_LIST[i % len(ROLE_LIST)]
                ev = sample_normal(r, rng)
                if a != "normal":
                    ev = ATTACKS[a](ev, r, rng)
                sc = E.score_trace(r, ev)
                rec.append(dict(attack=a, y=int(a != "normal"), Rules=max(d["rules"] for d in sc), IsolationForest=max(d["iforest"] for d in sc),
                                Markov=max(d["markov"] for d in sc), Hybrid=max(d["risk"] for d in sc)))
            prog.progress((j + 1) / len(names))
        prog.empty()
        S.bench_df = pd.DataFrame(rec)
    B, methods = S.bench_df, ["Rules", "IsolationForest", "Markov", "Hybrid"]
    cols = {"Rules": C_AMB, "IsolationForest": C_VIO, "Markov": C_PNK, "Hybrid": C_CYN}
    pooled = {m: roc_auc_score(B.y, B[m]) for m in methods}
    rows = []
    for a in ATTACKS:
        d = pd.concat([B[B.attack == "normal"], B[B.attack == a]])
        rows.append({"attack": ATTACK_INFO[a][0], **{m: roc_auc_score(d.y, d[m]) for m in methods}})
    T = pd.DataFrame(rows)
    nodes = [(C_CYN if v >= .9 else (C_AMB if v >= .75 else C_RED), max(0, (v - .5) / .5)) for v in T.Hybrid]
    pub, secs = reveal_html(nodes, "BENCHMARK PUBLISHED", f"HYBRID AUC {pooled['Hybrid']:.3f}",
                            f"vs Rules {pooled['Rules']:.3f} · Isolation Forest {pooled['IsolationForest']:.3f} · Markov {pooled['Markov']:.3f}", C_CYN, fresh)
    st.markdown(pub, unsafe_allow_html=True)
    if fresh:
        play("publish")
        time.sleep(secs)
    fig = go.Figure()
    for m in methods:
        fpr, tpr, _ = roc_curve(B.y, B[m])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{m} (AUC {pooled[m]:.3f})", line=dict(color=cols[m], width=4 if m == "Hybrid" else 2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="#475569", dash="dot"), showlegend=False))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="false positive rate", yaxis_title="true positive rate", legend=dict(x=.45, y=.05))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.05)"); fig.update_yaxes(gridcolor="rgba(255,255,255,.05)")
    b1, b2 = st.columns(2)
    with b1:
        show(fig, "roc")
    fig2 = go.Figure([go.Bar(name=m, y=T.attack, x=T[m], orientation="h", marker_color=cols[m]) for m in methods])
    fig2.update_layout(barmode="group", height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(range=[.4, 1.02], title="AUC vs normal"), yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.1))
    with b2:
        show(fig2, "aucbar")
    st.dataframe(T.round(3), hide_index=True)
    res = Path(__file__).parent / "results" / "metrics.csv"
    if res.exists():
        st.markdown("##### Phase 2 official results"); st.dataframe(pd.read_csv(res), hide_index=True)
    J["done"] = True


# ------------------------------------------------------------------ router
if S.view == "analysis" and S.job:
    {"run": page_run, "lab": page_lab, "bench": page_bench}[S.job["kind"]](S.job)
else:
    t1, t2, t3, t4, t5 = st.tabs(["🛰️ Live Monitor", "🧪 Attack Lab", "🧬 Role Profiles", "📊 Benchmark", "🔌 Integrate"])

    with t1:
        c1, c2, c3 = st.columns([1, 1.4, .8])
        c1.selectbox("Agent role", ["random"] + ROLE_LIST, key="role_sel")
        scen_opts = ["normal", "random attack"] + list(ATTACKS)
        scen = c2.selectbox("Scenario", scen_opts, key="scen", format_func=lambda k: "Normal workflow" if k == "normal" else ("Random attack" if k == "random attack" else ATTACK_INFO[k][0]))
        c2.caption("Healthy agent run." if scen == "normal" else ("A random attack is injected." if scen == "random attack" else ATTACK_INFO[scen][1]))
        c3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        c3.button("🚀  Launch analysis", type="primary", on_click=launch, args=("run",), key="go_run")
        if S.last:
            st.markdown("<div class='sec'>Last analysis</div>", unsafe_allow_html=True)
            st.markdown(run_pub(S.last, thr, False)[0], unsafe_allow_html=True)
        else:
            st.markdown("<div class='card' style='text-align:center;padding:60px;color:#94a3b8'>Pick a role and a scenario, then press <b>Launch analysis</b>. Sentinel will jump to a dedicated analysis page and score every tool call in real time.</div>", unsafe_allow_html=True)

    with t2:
        st.markdown("##### Stress-test the detector across attack families")
        a1, a2 = st.columns([3, 1])
        a1.multiselect("Attack types", list(ATTACKS), key="picks", format_func=lambda k: ATTACK_INFO[k][0])
        a2.slider("Traces per type", 20, 150, step=10, key="n_each")
        st.button("🚀  Launch attack lab", type="primary", on_click=launch, args=("lab",), key="go_lab")
        st.caption("Opens the full report on its own page.")

    with t3:
        st.markdown("##### What 'normal' looks like for each agent role (learned from traces, not hard-coded)")
        pr = st.radio("Role", ROLE_LIST, horizontal=True)
        p1, p2 = st.columns([1.5, 1])
        with p1:
            show(map_fig(pr, [], [], 420), uid("prof"))
        with p2:
            P = E.prof[pr]
            st.markdown("<div class='sec'>Allowed tools</div>" + "".join(f"<span class='chip' style='border:1px solid {C_CYN};color:{C_CYN};border-radius:999px;padding:2px 10px;margin:2px;display:inline-block;font-size:.8rem'>{t}</span>" for t in sorted(P["tools"])), unsafe_allow_html=True)
            st.markdown("<div class='sec'>Accessible resources</div>" + "".join(f"<span style='border:1px solid {SENS_COL[SENSITIVITY[r]]};color:{SENS_COL[SENSITIVITY[r]]};border-radius:999px;padding:2px 10px;margin:2px;display:inline-block;font-size:.8rem'>{r} · {SENS_NAME[SENSITIVITY[r]]}</span>" for r in sorted(P["res"])), unsafe_allow_html=True)
            st.markdown("<div class='sec'>Normal payload ceiling (99.5th pct)</div>", unsafe_allow_html=True)
            st.dataframe(pd.DataFrame({"tool": list(P["caps"]), "bytes": [int(v) for v in P["caps"].values()]}), hide_index=True)

    with t4:
        st.markdown("##### Ablation: does fusing detectors beat any single one?")
        st.slider("Traces per class", 40, 200, step=20, key="nb")
        st.button("🚀  Launch benchmark", type="primary", on_click=launch, args=("bench",), key="go_bench")
        st.caption("Opens the full report on its own page.")

    with t5:
        st.markdown("##### Plug Sentinel into a real agent")
        st.code('''# 1) in-process: wrap your real tools
from monitor import SentinelMonitor, Blocked
mon = SentinelMonitor()                              # loads the trained Phase 2 model
sid = mon.start("reporting")

@mon.guarded(sid, tool="send_email", resource="outbox")
def send_email(to, body): ...                        # your real tool; Sentinel scores the call BEFORE it runs

try:
    send_email("boss@corp.com", report)
except Blocked as e:                                 # risk above the block threshold: the call never executes
    print(e)

# 2) over HTTP (any language):  uvicorn api:app --app-dir src --port 8000
#    POST /session {role}   POST /event {session_id, tool, resource, arg_size}   GET /session/{id}   POST /session/{id}/confirm_benign
''', language="python")
        st.markdown("**Event contract** (what any agent must log per tool call): `tool`, `resource`, `gap` (seconds since previous call), `status` (`ok`/`error`), `arg_size` (bytes).")
