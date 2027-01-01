import json, os, time, traceback
from pathlib import Path
here = Path(__file__).resolve().parent
assert here.name == "ra-anytrial" and not any(k.startswith("RA_MAIL") for k in os.environ)
import research_agent
from research_agent import db
from research_agent.engine import datamap as DM
from research_agent.engine.budget import DropBudget
from research_agent.engine.drop import run_drop
from research_agent.engine.llm import LLM
from research_agent.health import apis
from research_agent.state.config import TopicConfig
from research_agent.state.store import Store, make_engine, utcnow
assert not any(k.startswith(("RA_MAIL", "RA_ADMIN_EMAIL")) for k in os.environ)
store = Store(make_engine(here / "data/state.sqlite"))
tid = next(t["topic_id"] for t in store.list_topics() if t["title"] == "China's rare earth export controls")
base = store.spend_since(utcnow().replace(hour=0, minute=0, second=0, microsecond=0))
gs = store.get_settings().model_copy(update={"global_daily_budget_usd": base + 1.0}); store.save_settings(gs)
cfg = TopicConfig.model_validate(store.get_topic(tid)["config"])
def show(label, x): print(f"\n===== {label}\n" + json.dumps(x, indent=1, default=str), flush=True)
con = db.connect_readonly(here / "data/market.duckdb")
try:
    did = store.request_drop(tid); t0 = time.time()
    r = run_drop(store, LLM(DropBudget(store, tid, did, cfg, gs)), con, tid, did, out_dir=here / "data/drops")
    d = store.get_drop(tid, did)
    show("round 3", {"status": d["status"], "error": d["error"], "headline": d["summary"], "cost": d["cost_usd"], "minutes": round((time.time() - t0) / 60, 1),
         "dates_ahead": r.ctx.get("dates_ahead"), "gates": r.gates, "plan": r.plan, "updates": r.updates,
         "workers": [{"id": w.hypothesis_id, "finding": w.finding, "stopped": w.stopped} for w in r.results], "article": getattr(r, "composed", None)})
    show("tool errors", [e for e in map(str, r.ctx.get("recent_moves") or []) if "error" in e])
    show("data map", DM.view(DM.sync(store, tid)))
except Exception: traceback.print_exc()
finally: con.close(); apis.flush(); print("ROUND FINISHED", flush=True)
