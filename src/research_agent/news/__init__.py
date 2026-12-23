"""News for the research agents: World News API (Indian business press, world news, sentiment)
and Benzinga (ticker-tagged US news).

- access.py: the workers' news_search tool, with a per-round search budget and a daily cap on
  World News API points (GlobalSettings.news_daily_points; the plan has 500 a day).
- sweep.py: a daily scheduler step that saves news for every active topic's stocks.
- Articles are saved (news_articles), so repeats and back-dated runs cost nothing. What news
  says is unverified: it is stored as "web" evidence, so its numbers can't be used in a drop."""
