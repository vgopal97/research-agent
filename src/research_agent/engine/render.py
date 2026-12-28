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
<h1 style="font-size:26px;line-height:1.25;margin:0 0 14px;">{{ c.headline }}{{ flag('headline') }}</h1>
<p style="font-size:18px;line-height:1.55;margin:0 0 18px;color:#292524;">{{ c.answer.text }}{{ cite(c.answer.evidence_ids) }}{{ flag('answer') }}</p>

{% if c.whats_new.text or c.no_material_change %}
<p style="font-size:14px;line-height:1.55;background:#f5f5f4;padding:10px 12px;border-radius:6px;margin:0 0 18px;"><b>Since the last drop:</b> {{ c.whats_new.text or 'no material change.' }}{{ cite(c.whats_new.evidence_ids) }}{{ flag('whats_new') }}</p>
{% endif %}

{% if c.figures %}
<table style="border-collapse:collapse;width:100%;font-size:14px;margin:0 0 18px;">
{% for f in c.figures %}
<tr><td style="padding:7px 8px 7px 0;border-bottom:1px solid #e7e5e4;vertical-align:top;color:#57534e;">{{ f.label }}</td>
<td style="padding:7px 8px;border-bottom:1px solid #e7e5e4;vertical-align:top;"><b>{{ f.value }}</b></td>
<td style="padding:7px 0 7px 8px;border-bottom:1px solid #e7e5e4;vertical-align:top;color:#57534e;">{{ f.compared_with }}{{ cite(f.evidence_ids) }}{{ flag('figures[%d]' % loop.index0) }}</td></tr>
{% endfor %}
</table>
{% endif %}

{% for s in c.sections %}{% set si = loop.index0 %}
<h2 style="font-size:19px;line-height:1.35;margin:28px 0 8px;">{{ s.heading }}{{ flag('sections[%d] heading' % si) }}</h2>
{% for p in s.paragraphs %}
<p style="font-size:16px;line-height:1.65;margin:0 0 14px;">{{ p.text }}{{ cite(p.evidence_ids) }}{{ flag('sections[%d].paragraphs[%d]' % (si, loop.index0)) }}</p>
{% endfor %}
{% endfor %}

{% if c.cases %}
<h2 style="font-size:19px;line-height:1.35;margin:28px 0 8px;">How it could play out</h2>
{% for x in c.cases %}
<p style="font-size:16px;line-height:1.65;margin:0 0 14px;"><b>{{ x.name }}{% if x.odds_in_10 %} (roughly {{ x.odds_in_10 }} in 10){% endif %}.</b> {{ x.text }}{{ cite(x.evidence_ids) }}{{ flag('cases[%d]' % loop.index0) }}</p>
{% endfor %}
{% if c.cases[0].odds_in_10 %}<p style="font-size:13px;line-height:1.55;margin:0 0 14px;color:#57534e;">The odds are the analyst's rough judgement, not a calculation from data.</p>{% endif %}
{% endif %}

{% if c.would_change_this %}
<h2 style="font-size:19px;line-height:1.35;margin:28px 0 8px;">What would change this answer</h2>
<ul style="padding-left:20px;margin:0;">
{% for w in c.would_change_this %}<li style="font-size:16px;line-height:1.6;margin:0 0 6px;">{{ w.text }}{{ cite(w.evidence_ids) }}{{ flag('would_change_this[%d]' % loop.index0) }}</li>
{% endfor %}</ul>
{% endif %}

{% if c.backlog_answers %}
<h2 style="font-size:19px;line-height:1.35;margin:28px 0 8px;">Your questions</h2>
{% for a in c.backlog_answers %}
<p style="font-size:15px;line-height:1.55;margin:0 0 4px;color:#57534e;"><i>{{ questions.get(a.item_id, '') }}</i></p>
<p style="font-size:16px;line-height:1.65;margin:0 0 14px;">{{ a.answer }}{{ cite(a.evidence_ids) }}{{ flag('backlog #%d' % a.item_id) }}</p>
{% endfor %}
{% endif %}

{% if c.next_steps %}
<h2 style="font-size:19px;line-height:1.35;margin:28px 0 8px;">What we look at next</h2>
<ul style="padding-left:20px;margin:0;">{% for w in c.next_steps %}<li style="font-size:15px;line-height:1.55;margin:0 0 4px;">{{ w }}</li>{% endfor %}</ul>
{% endif %}

<div style="margin-top:32px;padding-top:4px;border-top:1px solid #d6d3d1;">
{% if updates %}
<h3 style="font-size:14px;margin:18px 0 6px;color:#57534e;">How the view moved</h3>
<table style="border-collapse:collapse;width:100%;font-size:12px;color:#57534e;">
{% for u in updates %}
<tr><td style="padding:5px 4px 5px 0;border-bottom:1px solid #f5f5f4;vertical-align:top;">{{ u.claim }}{% if u.status == 'settled' %} (settled){% endif %}{% if u.unverified %} <span style="color:#b45309;">(unverified web)</span>{% endif %}</td>
<td style="padding:5px 0 5px 8px;border-bottom:1px solid #f5f5f4;vertical-align:top;white-space:nowrap;">{{ pct(u.before) }} → <b>{{ pct(u.after) }}</b> sure</td></tr>
{% endfor %}
</table>
{% endif %}

{% if refs %}
<h3 style="font-size:14px;margin:18px 0 6px;color:#57534e;">Sources</h3>
<ol style="padding-left:22px;margin:0;">{% for w in refs.values() %}<li style="font-size:12px;line-height:1.55;color:#57534e;">{% for l in w.links %}<a href="{{ l.url }}">{{ l.title }}</a>{% if not loop.last %}, {% endif %}{% endfor %}{{ w.text }}{% if not w.official %} (unverified){% endif %} <span style="color:#a8a29e;">{% for i in w.ids %}E{{ i }}{% if not loop.last %}, {% endif %}{% endfor %}</span></li>{% endfor %}</ol>
{% endif %}

{% if data_notes %}
<h3 style="font-size:14px;margin:18px 0 6px;color:#57534e;">Data notes</h3>
<ul style="padding-left:20px;margin:0;">{% for w in data_notes %}<li style="font-size:12px;line-height:1.55;color:#57534e;">{{ w }}</li>{% endfor %}</ul>
{% endif %}
</div>

<p style="font-size:12px;color:#78716c;line-height:1.5;margin:20px 0 0;">
Data as of {% for m, d in data_as_of.items() %}{{ m }} {{ d or 'n/a' }}{% if not loop.last %}, {% endif %}{% endfor %} (end of day, exchange time).
NSE figures in INR, US figures in USD; returns are price returns adjusted for splits and bonuses, excluding dividends.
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
{% if c.objection_answers %}<p style="margin:0 0 4px;"><b>Critic's objections</b></p>
<ul style="margin:0 0 8px;padding-left:18px;">{% for a in c.objection_answers %}<li>{{ a.objection }} — {{ a.answer }}{{ flag('objection on F%d' % a.finding_id) }}</li>{% endfor %}</ul>{% endif %}
{% if c.weak_spots %}<p style="margin:0 0 4px;"><b>Weak spots</b></p>
<ul style="margin:0 0 8px;padding-left:18px;">{% for w in c.weak_spots %}<li>{{ w }}</li>{% endfor %}</ul>{% endif %}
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

    # Sources in the order the text first cites them. Several lookups of one filing are one source.
    refs: dict[tuple, dict] = {}

    def cite(ids):
        keys = []
        for i in dict.fromkeys(ids):
            src = run.sources.get(i)
            if src is None:
                continue
            key = (src["text"], *(x["url"] for x in src["links"]))
            ref = refs.setdefault(key, {**src, "ids": []})
            if i not in ref["ids"]:
                ref["ids"].append(i)
            keys.append(key)
        if not keys:
            return ""
        order = list(refs)
        return Markup(' <span style="color:#a8a29e;font-size:11px;">['
                      + ", ".join(str(n) for n in sorted({order.index(k) + 1 for k in keys})) + "]</span>")

    worker_note = {}
    for r in run.results:
        f = r.finding
        worker_note[r.hypothesis_id] = (f"{f['result']}, {f['strength']}" if f else "no finding") + \
            (f"; stopped: {r.stopped}" if r.stopped else "") + f"; {r.tool_calls} tool calls"
    b = run.llm.budget
    now = datetime.now(timezone.utc).astimezone(IST)
    return _tmpl.render(
        title=run.ctx.get("title", run.topic["title"]), n=run.ctx.get("drop_number", "?"),
        when=now.strftime("%d %b %Y, %H:%M IST"), c=run.composed, updates=[u for u in getattr(run, "view", None) or run.updates if f"{u['before']:.0%}" != f"{u['after']:.0%}"],
        why=run.decision.why if getattr(run, "decision", None) else "", booked=getattr(run, "booked", []), refs=refs,
        questions={q["item_id"]: q["question"] for q in run.ctx.get("backlog", [])},
        data_as_of=run.ctx.get("data_as_of", {}), data_notes=run.ctx.get("data_notes", []), unverified=run.unverified, gates=run.gates,
        plan=run.plan, worker_note=worker_note, admin=admin, cost=b.cost, tokens=b.tokens, calls=b.calls,
        disclaimer=DISCLAIMER, pct=lambda p: f"{p:.0%}", flag=flag, cite=cite)


def strip_admin(html: str) -> str:
    """The stakeholder copy: drops the admin notes block."""
    import re

    return re.sub(r"<!--ADMIN-->.*?<!--/ADMIN-->", "", html, flags=re.S)
