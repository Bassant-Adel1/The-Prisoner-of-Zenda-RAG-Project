"""
01_documents.py

Step 1 of the RAG pipeline: load the raw source text and turn it into a list of
"documents" (one per chapter), each with metadata used later for filtering and
citation (title, chapter_title, setting, is_current, etc.).

Run standalone to preview the parsed corpus:
    python 01_documents.py
"""

import re
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "PrisonerOfZenda.txt")

CHAPTER_TITLES = {
    1: "The Rassendylls--With a Word on the Elphbergs",
    2: "Concerning the Colour of Men's Hair",
    3: "A Merry Evening with a Distant Relative",
    4: "The King Keeps his Appointment",
    5: "The Adventures of an Understudy",
    6: "The Secret of a Cellar",
    7: "His Majesty Sleeps in Strelsau",
    8: "A Fair Cousin and a Dark Brother",
    9: "A New Use for a Tea-Table",
    10: "A Great Chance for a Villain",
    11: "Hunting a Very Big Boar",
    12: "I Receive a Visitor and Bait a Hook",
    13: "An Improvement on Jacob's Ladder",
    14: "A Night Outside the Castle",
    15: "I Talk with a Tempter",
    16: "A Desperate Plan",
    17: "Young Rupert's Midnight Diversions",
    18: "The Forcing of the Trap",
    19: "Face to Face in the Forest",
    20: "The Prisoner and the King",
    21: "If Love Were All!",
    22: "Present, Past--and Future?",
}

# (setting, is_current) per chapter.
# is_current = False marks an in-story cover story / false lead that the plot later corrects.
SETTINGS_AND_CURRENCY = {
    1:  ("England", True),
    2:  ("Paris / Strelsau", True),
    3:  ("Zenda forest (hunting lodge)", True),
    4:  ("Strelsau", False),   # the fabricated "he is ill" cover story
    5:  ("Strelsau", True),
    6:  ("Strelsau", False),   # false lead: searching the wrong place for the King
    7:  ("Strelsau", True),
    8:  ("Strelsau", True),
    9:  ("Zenda Castle", True),
    10: ("Strelsau", True),
    11: ("Strelsau", True),
    12: ("Zenda Castle", True),
    13: ("Zenda Castle", True),  # Michael confirms the King is alive -- corrects Ch.6
    14: ("Zenda Castle", True),  # true location of the King confirmed -- corrects Ch.6
    15: ("Zenda Castle", True),
    16: ("Strelsau", True),
    17: ("Zenda Castle", True),
    18: ("Zenda Castle", True),
    19: ("Zenda Castle / forest", True),
    20: ("Zenda Castle", True),
    21: ("Strelsau", True),
    22: ("England", True),
}


def load_documents(path=DATA_PATH):
    """Parse the raw Project Gutenberg Prisoner of Zenda text into one document per
    chapter, and attach RAG-friendly metadata to each one."""

    raw = open(path, encoding="utf-8").read()

    start = raw.find("*** START OF THE PROJECT GUTENBERG")
    end = raw.find("*** END OF THE PROJECT GUTENBERG")
    body = raw[start:end]

    pattern = re.compile(r"\nCHAPTER (\d+)\r?\n")
    matches = list(pattern.finditer(body))

    section_lookup = {}
    for i, m in enumerate(matches):
        chapter_num = int(m.group(1))
        text_start = m.end()
        text_end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        section_text = body[text_start:text_end]
        section_text = section_text.replace("\r\n", "\n")
        section_text = re.sub(r"\n{2,}", " ", section_text)
        section_text = re.sub(r"\s+", " ", section_text).strip()
        section_lookup[chapter_num] = section_text

    documents = []
    for chapter_num in range(1, 23):
        setting, is_current = SETTINGS_AND_CURRENCY[chapter_num]
        documents.append({
            "document_id": chapter_num - 1,
            "title": f"Chapter {chapter_num}",
            "chapter_title": CHAPTER_TITLES[chapter_num],
            "setting": setting,
            "doc_type": "chapter",
            "narrative_position": f"{chapter_num:02d}",
            "is_current": is_current,
            "text": section_lookup[chapter_num],
        })
    return documents


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    total_words = sum(len(d["text"].split()) for d in docs)
    print(f"Total words: {total_words}")
    for d in docs[:3]:
        print(d["document_id"], d["title"], "-", d["chapter_title"], "| is_current:", d["is_current"])
