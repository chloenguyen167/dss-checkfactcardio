"""Test Guard 3 tầng (rule + NER + classifier fallback). Không cần model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.guard import Guard
from src.guard.ner import GazetteerNER
from src.guard.rules import rule_filter


def test_rules_reject_question():
    assert rule_filter("Cao huyết áp có nguy hiểm không?").reason == "question"
    assert rule_filter("Tại sao ăn mặn lại gây cao huyết áp").reason == "question"
    assert rule_filter("Cho em hỏi nhịp tim bao nhiêu là bình thường").reason == "question"


def test_rules_reject_opinion():
    assert rule_filter("Tôi thấy uống trà gừng rất tốt cho tim").reason == "personal_opinion"
    assert rule_filter("Hình như thuốc này không hợp với người già").reason == "personal_opinion"


def test_rules_reject_diagnosis():
    assert rule_filter("Tôi bị cao huyết áp đã 5 năm nay").reason == "personal_diagnosis"
    assert rule_filter("Bác sĩ bảo tôi bị rối loạn nhịp tim").reason == "personal_diagnosis"


def test_rules_reject_command_and_short():
    assert rule_filter("Hãy tư vấn cho tôi chế độ ăn tốt cho tim").reason == "command"
    assert rule_filter("muối huyết áp").reason == "too_short"


def test_rules_pass_factual_claim():
    assert rule_filter("Ăn nhiều muối gây cao huyết áp").verdict == "pass"
    assert rule_filter("Dầu cá omega-3 giúp giảm nguy cơ nhồi máu cơ tim").verdict == "pass"


def test_ner_extracts_cardio_entities():
    ner = GazetteerNER()
    ents = ner.extract("Ăn nhiều muối gây cao huyết áp")
    labels = {(e.text, e.label) for e in ents}
    assert ("muối", "SUBSTANCE") in labels
    assert ("cao huyết áp", "DISEASE") in labels


def test_ner_longest_match():
    ner = GazetteerNER()
    ents = ner.extract("Stress kéo dài gây nhồi máu cơ tim")
    texts = [e.text for e in ents]
    assert "nhồi máu cơ tim" in texts
    assert "cơ tim" not in texts  # không match chồng lên term dài


def test_guard_cascade():
    guard = Guard(load_config())
    assert guard.check("Cao huyết áp có nguy hiểm không?").valid is False
    assert guard.check("Hôm nay trời đẹp và mọi người vui vẻ").valid is False

    r = guard.check("Ăn nhiều muối gây cao huyết áp")
    assert r.valid is True
    assert len(r.entities) >= 2


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All guard tests passed.")
