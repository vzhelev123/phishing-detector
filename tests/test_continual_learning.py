"""Тестове за непрекъснатото самообучение. Работят в копие на модела (tmp папка) — истинският не се пипа."""
import json
import os
import shutil
from pathlib import Path

import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from src import continual_learning as cl
from src.feature_extractor import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "sample_emails"
FEATS = {c: 0.5 for c in FEATURE_COLUMNS}


# ------------------------------------------------------------------ автоматични етикети

def test_auto_label_confident_phishing():
    assert cl.auto_label(1.0, 0.5, ["a", "b", "c"], False, {}, live_dns=True) == 1


def test_auto_label_confident_legit():
    assert cl.auto_label(0.0, 0.0, [], True, {"dns_unavailable": 0}, live_dns=True) == 0


@pytest.mark.parametrize("infra,sandbox,reasons,trusted,dom,live", [
    (0.5, 0.2, ["a"], False, {}, True),                       # среден риск -> несигурно
    (1.0, 0.0, ["a", "b"], False, {}, True),                  # висок риск, но малко причини
    (0.0, 0.0, [], True, {"dns_unavailable": 1}, True),       # без DNS не можем да потвърдим
    (0.0, 0.0, [], True, {}, False),                          # --no-dns
])
def test_auto_label_uncertain_cases_are_skipped(infra, sandbox, reasons, trusted, dom, live):
    assert cl.auto_label(infra, sandbox, reasons, trusted, dom, live) is None


# ------------------------------------------------------------------ хранилище

def test_store_dedupes_and_manual_wins(tmp_path):
    st = cl.FeedbackStore(tmp_path)
    assert st.add("h1", "auto", 1, "x.xyz", FEATS)
    assert not st.add("h1", "auto", 1, "x.xyz", FEATS)        # същият имейл, същият етикет
    assert st.add("h1", "manual", 0, "x.xyz", FEATS)          # ръчната корекция се записва
    assert not st.add("h1", "auto", 1, "x.xyz", FEATS)        # автоматичният не може да я презапише
    X, y, w = st.dataset()
    assert len(y) == 1 and y[0] == 0 and w[0] == cl.SOURCE_WEIGHTS["manual"]
    assert st.has_manual("h1")
    assert st.pending() == 2
    st.mark_trained()
    assert st.pending() == 0


def test_store_keeps_no_email_content(tmp_path):
    st = cl.FeedbackStore(tmp_path)
    st.add("h1", "auto", 1, "evil.xyz", FEATS)
    header = st.csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header == cl.FIELDS
    assert not {"subject", "body", "body_text", "from_raw"} & set(header)


# ------------------------------------------------------------------ дообучение в копие на модела

@pytest.fixture()
def project_copy(tmp_path):
    shutil.copytree(ROOT / "models", tmp_path / "models", ignore=shutil.ignore_patterns("history"))
    return tmp_path


def test_learner_fine_tunes_and_rollback(project_copy):
    from src.nn_model import load_bundle
    model, scaler, _ = load_bundle(project_copy / "models")
    logs = []
    learner = cl.ContinualLearner(project_copy, model, scaler, train_every=2, log=logs.append)
    learner.add_manual((SAMPLES / "01_legit_github.eml").read_bytes(), 0)
    learner.add_manual((SAMPLES / "02_ai_phishing_revolut.eml").read_bytes(), 1)
    res = learner.maybe_train()
    assert res is not None and res["status"] in ("accepted", "rejected")
    assert learner.store.pending() == 0
    cfg = json.loads((project_copy / "models" / "config.json").read_text(encoding="utf-8"))
    if res["status"] == "accepted":
        assert cfg["continual_learning"]["version"] == 1
        assert any((project_copy / "models" / "history").iterdir())
        assert cl.rollback(project_copy / "models") is not None
        cfg = json.loads((project_copy / "models" / "config.json").read_text(encoding="utf-8"))
        assert cfg.get("continual_learning", {}).get("version", 0) == 0


def test_fine_tune_without_buffers_is_safe(tmp_path):
    shutil.copytree(ROOT / "models", tmp_path / "models", ignore=shutil.ignore_patterns("history", cl.BUFFERS_FILE))
    from src.nn_model import load_bundle
    model, scaler, _ = load_bundle(tmp_path / "models")
    st = cl.FeedbackStore(tmp_path / "data")
    st.add("h", "manual", 1, "x", FEATS)
    assert cl.fine_tune(model, scaler, tmp_path / "models", st, log=lambda *_: None)["status"] == "no_buffers"


# ------------------------------------------------------------------ учене от Gmail папки

class _FakeImap:
    """Минимална имитация на imaplib за папките Phishing/Legit."""
    def __init__(self, folders):
        self.folders, self.current = folders, None

    def select(self, name, readonly=False):
        name = name.strip('"')
        if name in self.folders or name == "INBOX":
            self.current = name
            return "OK", [b"1"]
        return "NO", [b"no such folder"]

    def uid(self, cmd, *args):
        msgs = self.folders.get(self.current, {})
        if cmd == "search":
            return "OK", [b" ".join(msgs.keys())]
        return "OK", [(b"1 (BODY[] {1}", msgs[args[0]]), b")"]


def test_learning_from_gmail_folders(tmp_path):
    from analyze_email import _learn_from_imap_folders
    learner = cl.ContinualLearner(tmp_path, model=None, scaler=None, train_every=999, log=lambda *_: None)
    fake = _FakeImap({"Phishing": {b"7": (SAMPLES / "03_ai_phishing_invoice_malware.eml").read_bytes()}})
    learned = set()
    _learn_from_imap_folders(fake, learner, {"Phishing": 1, "Legit": 0}, learned)   # "Legit" липсва -> пропуска се
    _learn_from_imap_folders(fake, learner, {"Phishing": 1, "Legit": 0}, learned)   # второ минаване -> без дубликати
    c = learner.store.counts()
    assert c["total"] == 1 and c["phishing"] == 1 and c["manual"] == 1
    assert fake.current == "INBOX"
