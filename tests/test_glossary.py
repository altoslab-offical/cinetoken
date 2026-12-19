from pathlib import Path

from cinetoken.model import Ingest
from cinetoken.project import Project, apply_glossary, load_glossary


def _ing():
    return Ingest.model_validate({"sentences": [{"id": "s01", "src": "v_a", "start": 0, "end": 3,
        "text": "Rokai bought it, Kaisen at said wow.",
        "words": [{"w": " Rokai", "start": 0, "end": .4}, {"w": " bought", "start": .4, "end": .8},
                  {"w": " it,", "start": .8, "end": 1}, {"w": " Kaisen", "start": 1, "end": 1.4},
                  {"w": " at", "start": 1.4, "end": 1.6}, {"w": " said", "start": 1.6, "end": 2},
                  {"w": " wow.", "start": 2, "end": 2.4}]}]})


def test_glossary_fixes_text_and_burned_words(tmp_path):
    (tmp_path / "glossary.toml").write_text('[names]\n"RaKai" = ["Rakhal", "Rokai"]\n"Kai Cenat" = ["Kaisen at"]\n')
    ing = apply_glossary(_ing(), load_glossary(tmp_path / "glossary.toml"))
    s = ing.sentences[0]
    assert s.text == "RaKai bought it, Kai Cenat said wow."
    assert [w.w for w in s.words[:5]] == [" RaKai", " bought", " it,", " Kai", " Cenat"]


def test_project_applies_glossary_on_load_without_touching_the_file(tmp_path):
    p = Project(tmp_path)
    p.save_ingest(_ing())
    raw = p.ingest_path.read_text()
    (tmp_path / "glossary.toml").write_text('"RaKai" = "Rokai"\n')
    assert p.load_ingest().sentences[0].text.startswith("RaKai")
    assert p.ingest_path.read_text() == raw
