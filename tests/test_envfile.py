import os

from research_agent import envfile


def test_parse():
    text = open(os.path.join(os.path.dirname(__file__), "..", ".env.example")).read()
    v = envfile.parse(text)
    assert v["RA_LEAD_MODEL"] == "openai:gpt-6.2-sol"
    assert "MASSIVE_API_KEY" not in v and "OPENAI_API_KEY" not in v   # empty placeholders skipped
    v = envfile.parse('export A=1\nB="x # y"\nC=\'q\'\nD=z  # note\n# E=1\nbad line\nF="a\\nb"\n')
    assert v == {"A": "1", "B": "x # y", "C": "q", "D": "z", "F": "a\nb"}


def test_load_does_not_override_shell(tmp_path, monkeypatch):
    p = tmp_path / ".env"
    p.write_text("RA_T1=file\nRA_T2=file\n")
    p.chmod(0o600)
    monkeypatch.delenv("RA_NO_DOTENV")
    monkeypatch.setenv("RA_ENV_FILE", str(p))
    monkeypatch.setenv("RA_T1", "shell")
    monkeypatch.delenv("RA_T2", raising=False)
    assert envfile.load() == p
    assert os.environ["RA_T1"] == "shell" and os.environ["RA_T2"] == "file"
    monkeypatch.delenv("RA_T2")
