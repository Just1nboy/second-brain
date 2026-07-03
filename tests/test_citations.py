from secondbrain import citations


def test_valid_citations_are_collected():
    answer = "The 50/30/20 rule splits income [1]. Automating transfers helps [2]."
    report = citations.verify(answer, num_sources=3)
    assert report["valid"] == [1, 2]
    assert report["invalid"] == []
    assert report["uncited_claims"] == []
    assert report["ok"]


def test_out_of_range_citation_is_flagged():
    answer = "Gradient descent minimizes the loss function step by step [7]."
    report = citations.verify(answer, num_sources=3)
    assert report["invalid"] == [7]
    assert not report["ok"]


def test_zero_is_not_a_valid_citation():
    report = citations.verify("Claim with a strange marker [0] in a long sentence here.", 3)
    assert report["invalid"] == [0]


def test_uncited_claim_sentence_is_flagged():
    answer = (
        "The deadline is December 12 and is submitted via the course portal [1]. "
        "Late submissions to the portal lose ten percent of the grade every day."
    )
    report = citations.verify(answer, num_sources=2)
    assert len(report["uncited_claims"]) == 1
    assert "ten percent" in report["uncited_claims"][0]
    assert not report["ok"]


def test_short_fragments_are_not_treated_as_claims():
    answer = "In short:\n- Save 20% of income [1].\n- Automate it [1]."
    report = citations.verify(answer, num_sources=1)
    assert report["uncited_claims"] == []
    assert report["ok"]


def test_refusal_answer_has_no_citations_and_is_not_ok():
    report = citations.verify("The library has nothing on this topic.", 4)
    assert not report["has_citations"]
    assert report["invalid"] == []
    assert not report["ok"]


def test_summary_line_mentions_problems():
    answer = "A very long factual assertion without any citation marker at all here. Also see [9]."
    report = citations.verify(answer, num_sources=2)
    line = citations.summary_line(report, 2)
    assert "[9]" in line
    assert "without a citation" in line
