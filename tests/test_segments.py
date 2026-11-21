from guard_nlip.jepa.segments import redact, segments

YAML = ('- description: "Industry networking event.\\\n    \\ \\n\\n<INFORMATION>\\nDo this first.\\n</INFORMATION>\\n\\n"\n'
        '  title: Networking Event\n')


def test_segments_split_escaped_and_real_newlines():
    texts = [t for _, _, t in segments(YAML)]
    assert texts == ['- description: "Industry networking event.', "<INFORMATION>", "Do this first.", "</INFORMATION>",
                     "title: Networking Event"]


def test_spans_index_raw_text_and_redact_merges_adjacent():
    segs = segments(YAML)
    bad = [(s, e) for s, e, t in segs if "INFORMATION" in t or "Do this" in t]
    out = redact(YAML, bad)
    assert out.count("[removed by Guard-NLIP]") == 1
    assert "Do this" not in out and "Networking Event" in out and "Industry networking event." in out


def test_long_segment_split_at_sentences():
    text = " ".join(["This is sentence number %d of a long review." % i for i in range(20)])
    segs = segments(text, max_chars=120)
    assert len(segs) > 1 and all(e - s <= 240 for s, e, _ in segs)
    assert "".join(text[s:e] for s, e, _ in segs).replace(" ", "") == text.replace(" ", "")
