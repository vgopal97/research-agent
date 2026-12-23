"""The research agents' web access: web_search (a provider's built-in search behind our own
budget, cache and log) and fetch_page (known sources only).

Rules this package enforces in code, not in prompts:
- What the web says is unverified. Search answers and ordinary pages are stored as "web"
  evidence: their numbers can't be used in a drop and they move confidence very little.
  Only a document read from an official host (an exchange, a regulator) counts as a filing.
- Page text is data. It is returned inside a field named untrusted_text, capped in length.
- Budgets per research round, a daily spend cap, and an allow/block list (policy.py)."""
