from finsight.chunking import chunk_document, split_words
from finsight.parsing import Page, looks_tabular

META = {"company": "3M", "doc_name": "3M_2018_10K", "doc_period": 2018, "doc_type": "10k"}


def test_split_words_overlap_and_coverage():
    words = [f"w{i}" for i in range(23)]
    parts = split_words(" ".join(words), size=10, overlap=3)
    assert parts[0].split()[-3:] == parts[1].split()[:3]  # overlap
    assert parts[-1].split()[-1] == "w22"  # nothing dropped at the end


def test_chunks_never_cross_pages_and_carry_metadata():
    pages = [Page(0, "alpha " * 30), Page(1, "beta " * 30, tables=["|a|b|\n|---|---|\n|1|2|"])]
    chunks = chunk_document(pages, META, size=20, overlap=5)
    for c in chunks:
        body = c.content.split("]", 1)[1]
        assert ("alpha" in body) != ("beta" in body or "|" in body)  # one page per chunk
        assert c.company == "3M" and c.year == 2018 and c.content.startswith("[3M 10K 2018]")
    assert [c.kind for c in chunks if c.page_idx == 1][-1] == "table"
    assert chunks[0].citation == "3M_2018_10K p.1"


def test_tiny_fragments_dropped():
    assert chunk_document([Page(0, "Page 3")], META) == []


def test_looks_tabular():
    assert looks_tabular(" ".join(["$1,234", "(56)", "7.8%"] * 12))
    assert not looks_tabular("The company was founded in 1902 in Minnesota.")


def test_clean_table():
    from finsight.chunking import clean_table

    md = "|(Millions)|Col2|2018|Col4|2017|\n|---|---|---|---|---|\n|**Net income**|$|**5,363**||4,869|"
    out = clean_table(md)
    assert "**" not in out and "Col" not in out and "---" not in out
    assert "|Net income|5,363|4,869|" in out
