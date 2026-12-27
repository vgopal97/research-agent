import os

os.environ["RA_NO_DOTENV"] = "1"  # never load a real .env (keys, mailbox) into tests
os.environ["RA_NO_TRACE"] = "1"   # tests that need traces set RA_TRACE_DIR and clear this
for _k in ("WORLD_NEWS_API_KEY", "BENZINGA_API_KEY", "BENNZINGA_API_KEY", "UPSTOX_ANALYTICS_TOKEN",
           "ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY"):
    os.environ.pop(_k, None)      # never call the real news or price APIs; tests that need a key set a fake one
