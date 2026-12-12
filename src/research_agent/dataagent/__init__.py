"""Milestone 5: data requests, the scout and the data agent (design doc: data layer).

  request   a worker asks for data it couldn't find (hypothesis + link to the topic's stocks)
  scope     code checks the request; a small model judges in/adjacent/out of scope
  scout     web search and page reading, no credentials, no database: returns sources only
  agent     checks the catalog, asks the scout, writes a declarative feed spec (never code),
            tests it, then the pipeline stages, validates, promotes and catalogs the data
  feeds     the scheduler runs active feeds daily; a broken feed gets <= 3 repairs a day
"""
