"""Step 6b: the template renders the lead's JSON (plus the code-computed ledger table) to an
HTML email. The model never writes HTML."""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from jinja2 import Environment, select_autoescape

IST = ZoneInfo("Asia/Kolkata")

DISCLAIMER = ("This is educational research for a closed group, not investment advice or a recommendation "
              "to buy or sell any security. Figures are end-of-day, from the sources named, and may contain "
              "errors. Past patterns may not repeat.")

TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{{ title }} · drop {{ n }}</title></head>
<body style="margin:0;padding:0;background:#f5f5f4;font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#1c1917;">
<div style="max-width:680px;margin:0 auto;padding:24px;background:#ffffff;">
<p style="font-size:12px;color:#78716c;margin:0 0 4px;">{{ title }} · research drop {{ n }} · {{ when }}</p>
<h1 style="font-size:22px;line-height:1.3;margin:0 0 12px;">{{ c.headline }}{{ flag('headline') }}</h1>
<p style="font-size:15px;line-height:1.55;margin:0 0 20px;">{{ c.summary }}{{ flag('summary') }}</p>

{% if c.no_material_change %}
<p style="font-size:14px;background:#f5f5f4;padding:10px 12px;border-radius:6px;">No material change since the last drop.</p>
{% endif %}

{% for s in c.sections %}{% set si = loop.index0 %}
<h2 style="font-size:16px;margin:22px 0 8px;">{{ s.title }}</h2>
<ul style="padding-left:20px;margin:0;">
{% for it in s['items'] %}
<li style="font-size:14px;line-height:1.55;margin:0 0 8px;">{{ it.text }}{{ cite(it.evidence_ids) }}{{ flag('sections[%d].items[%d]' % (si, loop.index0)) }}</li>
{% endfor %}
</ul>
{% endfor %}

{% if updates %}
<h2 style="font-size:16px;margin:22px 0 8px;">How the view moved</h2>
<table style="border-collapse:collapse;width:100%;font-size:13px;">
<tr style="text-align:left;color:#78716c;"><th style="padding:6px 4px;border-bottom:1px solid #e7e5e4;">Claim</th>
<th style="padding:6px 4px;border-bottom:1px solid #e7e5e4;white-space:nowrap;">Confidence</th>
<th style="padding:6px 4px;border-bottom:1px solid #e7e5e4;">Evidence</th></tr>
{% for u in updates %}
<tr><td style="padding:6px 4px;border-bottom:1px solid #f5f5f4;vertical-align:top;">{{ u.claim }}{% if u.status == 'settled' %} <span style="color:#15803d;">(settled)</span>{% endif %}</td>
<td style="padding:6px 4px;border-bottom:1px solid #f5f5f4;vertical-align:top;white-space:nowrap;">{{ pct(u.before) }} → <b>{{ pct(u.after) }}</b>{% if u.capped %}<sup title="capped at ±1.5 log-odds per drop">cap</sup>{% endif %}</td>
<td style="padding:6px 4px;border-bottom:1px solid #f5f5f4;vertical-align:top;color:#57534e;">{{ u.strength.replace('_', ' ') }} {{ u.kind }}{% if u.unverified %} <span style="color:#b45309;">(unverified web)</span>{% endif %}{{ cite(u.evidence_ids) }}</td></tr>
{% endfor %}
</table>
{% endif %}

{% if c.backlog_answers %}
<h2 style="font-size:16px;margin:22px 0 8px;">Your questions</h2>
{% for a in c.backlog_answers %}
<p style="font-size:14px;line-height:1.55;margin:0 0 4px;color:#57534e;"><i>{{ questions.get(a.item_id, '') }}</i></p>
<p style="font-size:14px;line-height:1.55;margin:0 0 12px;">{{ a.answer }}{{ cite(a.evidence_ids) }}{{ flag('backlog #%d' % a.item_id) }}</p>
{% endfor %}
{% endif %}

{% if c.objection_answers %}
<h2 style="font-size:16px;margin:22px 0 8px;">Challenges we tested</h2>
{% for a in c.objection_answers %}
<p style="font-size:14px;line-height:1.55;margin:0 0 4px;"><b>Objection:</b> {{ a.objection }}</p>
<p style="font-size:14px;line-height:1.55;margin:0 0 12px;"><b>Answer:</b> {{ a.answer }}{{ cite(a.evidence_ids) }}{{ flag('objection on F%d' % a.finding_id) }}</p>
{% endfor %}
{% endif %}

{% if c.weak_spots %}
<h2 style="font-size:16px;margin:22px 0 8px;">Weak spots</h2>
<ul style="padding-left:20px;margin:0;">{% for w in c.weak_spots %}<li style="font-size:14px;line-height:1.55;">{{ w }}</li>{% endfor %}</ul>
{% endif %}

{% if c.next_steps %}
<h2 style="font-size:16px;margin:22px 0 8px;">Next drop</h2>
<ul style="padding-left:20px;margin:0;">{% for w in c.next_steps %}<li style="font-size:14px;line-height:1.55;">{{ w }}</li>{% endfor %}</ul>
{% endif %}

{% if links %}
<h2 style="font-size:16px;margin:22px 0 8px;">Pages cited</h2>
<ul style="padding-left:20px;margin:0;">{% for w in links %}<li style="font-size:13px;line-height:1.55;color:#57534e;">[{% for i in w.evidence_ids %}E{{ i }}{% if not loop.last %}, {% endif %}{% endfor %}] <a href="{{ w.url }}">{{ w.title }}</a>{% if not w.official %} (unverified){% endif %}</li>{% endfor %}</ul>
{% endif %}

{% if data_notes %}
<h2 style="font-size:16px;margin:22px 0 8px;">Data notes</h2>
<ul style="padding-left:20px;margin:0;">{% for w in data_notes %}<li style="font-size:13px;line-height:1.55;color:#57534e;">{{ w }}</li>{% endfor %}</ul>
{% endif %}

<p style="font-size:12px;color:#78716c;line-height:1.5;margin:24px 0 0;">
Data as of {% for m, d in data_as_of.items() %}{{ m }} {{ d or 'n/a' }}{% if not loop.last %}, {% endif %}{% endfor %} (end of day, exchange time).
NSE figures in INR, US figures in USD; returns are price returns adjusted for splits and bonuses, excluding dividends.
Bracketed references like [E12] point to the stored tool output behind each figure.
{% if unverified %}<br><span style="color:#b45309;">⚠ marks a statement with a number the verifier could not trace to a tool output.</span>{% endif %}</p>
<p style="font-size:11px;color:#a8a29e;line-height:1.5;margin:12px 0 0;">{{ disclaimer }}</p>

{% if admin %}<!--ADMIN-->
<div style="margin-top:28px;padding-top:12px;border-top:2px dashed #d6d3d1;font-size:12px;color:#57534e;">
<p style="margin:0 0 6px;"><b>Admin notes</b> (not sent to stakeholders) · cost ${{ '%.2f' % cost }} · {{ '{:,}'.format(tokens) }} tokens · {{ calls }} model calls</p>
{% if why %}<p style="margin:0 0 6px;"><b>Why this drop went out:</b> {{ why }}</p>{% endif %}
{% if booked %}<p style="margin:0 0 4px;"><b>Wake-ups</b></p>
<ul style="margin:0 0 8px;padding-left:18px;">{% for b in booked %}<li>{{ b }}</li>{% endfor %}</ul>{% endif %}
<p style="margin:0 0 4px;"><b>Quality gates</b></p>
<ul style="margin:0 0 8px;padding-left:18px;">{% for g in gates %}<li>{{ '✓' if g.ok else '✗' }} {{ g.gate }}{% if g.detail %} — {{ g.detail }}{% endif %}</li>{% endfor %}</ul>
<p style="margin:0 0 4px;"><b>Plan</b>{% if plan.notes %}: {{ plan.notes }}{% endif %}</p>
<ul style="margin:0 0 8px;padding-left:18px;">{% for h in plan.hypotheses %}<li>{{ h.id }} [{{ h.origin }}] {{ h.statement }} — {{ worker_note.get(h.id, '') }}</li>{% endfor %}</ul>
{% if unverified %}<p style="margin:0 0 4px;"><b>Untraced numbers</b></p>
<ul style="margin:0;padding-left:18px;">{% for u in unverified %}<li>{{ u.where }}: {{ u.text }}</li>{% endfor %}</ul>{% endif %}
</div>
<!--/ADMIN-->{% endif %}
</div></body></html>
"""

_env = Environment(autoescape=select_autoescape(default=True, default_for_string=True))
_tmpl = _env.from_string(TEMPLATE)


def render_html(run, admin: bool = True) -> str:
    from markupsafe import Markup

    bad_where = {u["where"] for u in run.unverified}

    def flag(where):
        return Markup(' <span style="color:#b45309;" title="number not traced to a tool output">⚠</span>') \
            if where in bad_where else ""

    def cite(ids):
        if not ids:
            return ""
        return Markup(' <span style="color:#a8a29e;font-size:11px;">[' + ", ".join(f"E{int(i)}" for i in ids) + "]</span>")

    worker_note = {}
    for r in run.results:
        f = r.finding
        worker_note[r.hypothesis_id] = (f"{f['result']}, {f['strength']}" if f else "no finding") + \
            (f"; stopped: {r.stopped}" if r.stopped else "") + f"; {r.tool_calls} tool calls"
    b = run.llm.budget
    now = datetime.now(timezone.utc).astimezone(IST)
    return _tmpl.render(
        title=run.ctx.get("title", run.topic["title"]), n=run.ctx.get("drop_number", "?"),
        when=now.strftime("%d %b %Y, %H:%M IST"), c=run.composed, updates=getattr(run, "view", None) or run.updates,
        why=run.decision.why if getattr(run, "decision", None) else "", booked=getattr(run, "booked", []), links=getattr(run, "links", []),
        questions={q["item_id"]: q["question"] for q in run.ctx.get("backlog", [])},
        data_as_of=run.ctx.get("data_as_of", {}), data_notes=run.ctx.get("data_notes", []), unverified=run.unverified, gates=run.gates,
        plan=run.plan, worker_note=worker_note, admin=admin, cost=b.cost, tokens=b.tokens, calls=b.calls,
        disclaimer=DISCLAIMER, pct=lambda p: f"{p:.0%}", flag=flag, cite=cite)


def strip_admin(html: str) -> str:
    """The stakeholder copy: drops the admin notes block."""
    import re

    return re.sub(r"<!--ADMIN-->.*?<!--/ADMIN-->", "", html, flags=re.S)
