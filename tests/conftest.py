import os

os.environ["RA_NO_DOTENV"] = "1"  # never load a real .env (keys, mailbox) into tests
os.environ["RA_NO_TRACE"] = "1"   # tests that need traces set RA_TRACE_DIR and clear this
