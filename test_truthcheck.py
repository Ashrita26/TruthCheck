"""
Simple automated checks for TruthCheck using the three sample test cases
from the project guide (runs with standard Python 3, zero installs needed).

Run with:
    python test_truthcheck.py
"""

from offline_engine import analyze_text


def run_tests():
    # Empty and short input validation
    empty_result = analyze_text("   ")
    assert "error" in empty_result, "Empty input should return a warning message."

    short_result = analyze_text("Too short text")
    assert "error" in short_result, "Text with fewer than 5 words should return a warning."

    # Test Case 1 - Positive text
    positive_text = (
        "The new education system is wonderful and provides amazing "
        "opportunities for students. It helps everyone learn new skills "
        "and improve their future."
    )
    pos = analyze_text(positive_text)
    assert pos["sentiment"] == "Positive", f"Expected Positive, got {pos['sentiment']}"
    assert "wonderful" in pos["signals"]["emotional"]
    assert "amazing" in pos["signals"]["emotional"]
    assert "everyone" in pos["signals"]["absolute"]

    # Test Case 2 - Negative text
    negative_text = (
        "This is a shocking disaster. The situation is horrible and "
        "extremely dangerous. Everyone should be worried!"
    )
    neg = analyze_text(negative_text)
    assert neg["sentiment"] == "Negative", f"Expected Negative, got {neg['sentiment']}"
    for expected_word in ("shocking", "disaster", "horrible", "dangerous"):
        assert expected_word in neg["signals"]["emotional"], f"Missing {expected_word}"
    assert neg["cautionScore"] > pos["cautionScore"], "Negative test should score higher caution."

    # Test Case 3 - Neutral text
    neutral_text = (
        "The university conducted an examination on Monday. Students "
        "submitted their answer sheets after completing the examination."
    )
    neu = analyze_text(neutral_text)
    assert neu["sentiment"] == "Neutral", f"Expected Neutral, got {neu['sentiment']}"
    assert neu["signals"]["emotional"] == []
    assert neu["signals"]["absolute"] == []
    assert neu["cautionScore"] == 0

    print("All TruthCheck tests passed!\n")
    for label, res in [
        ("Test Case 1 (Positive)", pos),
        ("Test Case 2 (Negative)", neg),
        ("Test Case 3 (Neutral)", neu),
    ]:
        print(
            f"{label}: sentiment={res['sentiment']} "
            f"(compound={res['sentimentScores']['compound']}), "
            f"caution={res['cautionScore']}/100 ({res['cautionLevel']}), "
            f"emotional={res['signals']['emotional']}, "
            f"absolute={res['signals']['absolute']}"
        )


if __name__ == "__main__":
    run_tests()
