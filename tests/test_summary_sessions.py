"""Summary tab: grouping barks into sessions."""

from fakes import FakeWorksheet
from nest_dog_bark_logger import SheetLogger

HEADER = [
    "Date", "Start Time", "End Time", "Duration (min)", "Bark Count", "Week",
    "", "Date", "Minutes", "", "Week", "Minutes",
]


def summary_row(sessions_a_to_f=("",) * 6, helpers_h_to_l=("",) * 5, misplaced_k_to_p=None):
    """One Summary row: a session in A:F, helper formula output in H:L, and
    optionally a session that an earlier version appended to K:P."""
    row = list(sessions_a_to_f) + [""] + list(helpers_h_to_l)
    if misplaced_k_to_p:
        row = row[:10] + list(misplaced_k_to_p)
    return row


# Sessions the old append_row call wrote to K:P on the production sheet.
MISPLACED = [
    ["2026-04-18", "11:06 AM", "11:06 AM", "1", "1", "2026-W16"],
    ["2026-04-18", "12:04 PM", "12:04 PM", "1", "1", "2026-W16"],
    ["2026-04-25", "5:18 PM", "5:18 PM", "1", "1", "2026-W17"],
    ["2026-04-28", "6:52 PM", "6:52 PM", "1", "1", "2026-W18"],
    ["2026-04-28", "7:52 PM", "7:52 PM", "1", "1", "2026-W18"],
    ["2026-05-04", "11:46 AM", "11:46 AM", "1", "1", "2026-W19"],
    ["2026-05-18", "12:02 PM", "12:02 PM", "1", "1", "2026-W21"],
    ["2026-05-19", "6:05 PM", "6:05 PM", "1", "1", "2026-W21"],
    ["2026-07-26", "7:08 PM", "7:08 PM", "1", "1", "2026-W30"],
]


def record(ws, timestamp_utc):
    SheetLogger(sdm_client=None).record_bark(ws, timestamp_utc)


def test_first_bark_is_written_to_an_explicit_A_to_F_range():
    # append_row lets the Sheets API pick the columns; in production it put
    # every session in K:P, where neither the charts nor the session logic look.
    ws = FakeWorksheet([HEADER])

    record(ws, "2026-04-18T18:06:43.705Z")  # 11:06 AM Pacific

    assert ws.writes == [
        ("A2:F2", [["2026-04-18", "11:06 AM", "11:06 AM", 1, 1, "2026-W16"]]),
    ]


def test_bark_within_five_minutes_extends_the_session():
    ws = FakeWorksheet([
        HEADER,
        summary_row(["2026-04-18", "11:06 AM", "11:06 AM", "1", "1", "2026-W16"],
                    ["2026-04-18", "1", "", "2026-W16", "1"]),
    ])

    record(ws, "2026-04-18T18:10:00.000Z")  # 11:10 AM, 4 minutes later

    assert ws.row(2) == ["2026-04-18", "11:06 AM", "11:10 AM", "4", "2", "2026-W16"]
    assert ws.row(3) == [""] * 6


def test_bark_five_minutes_after_the_last_starts_a_new_session():
    ws = FakeWorksheet([
        HEADER,
        summary_row(["2026-04-18", "11:06 AM", "11:06 AM", "1", "1", "2026-W16"],
                    ["2026-04-18", "1", "", "2026-W16", "1"]),
    ])

    record(ws, "2026-04-18T18:11:00.000Z")  # 11:11 AM, exactly 5 minutes later

    assert ws.row(2) == ["2026-04-18", "11:06 AM", "11:06 AM", "1", "1", "2026-W16"]
    assert ws.row(3) == ["2026-04-18", "11:11 AM", "11:11 AM", "1", "1", "2026-W16"]


def test_session_that_crosses_midnight_keeps_extending():
    ws = FakeWorksheet([
        HEADER,
        summary_row(["2026-04-18", "11:58 PM", "12:01 AM", "3", "2", "2026-W16"],
                    ["2026-04-18", "3", "", "2026-W16", "3"]),
    ])

    record(ws, "2026-04-19T07:03:00.000Z")  # 12:03 AM Pacific on the 19th

    assert ws.row(2) == ["2026-04-18", "11:58 PM", "12:03 AM", "5", "3", "2026-W16"]
    assert ws.row(3) == [""] * 6


def test_new_session_goes_under_the_header_when_old_sessions_sit_in_K_to_P():
    ws = FakeWorksheet([HEADER] + [summary_row(misplaced_k_to_p=r) for r in MISPLACED])

    record(ws, "2026-12-14T19:30:00.000Z")  # 11:30 AM

    assert ws.row(2) == ["2026-12-14", "11:30 AM", "11:30 AM", "1", "1", "2026-W51"]
    assert ws.row(3) == [""] * 6


def test_extends_the_last_A_to_F_session_when_K_to_P_has_more_rows():
    rows = [HEADER] + [summary_row(misplaced_k_to_p=r) for r in MISPLACED]
    rows[1] = summary_row(["2026-12-14", "11:30 AM", "11:30 AM", "1", "1", "2026-W51"],
                          ["2026-12-14", "1", "", "2026-W51", "1"],
                          misplaced_k_to_p=MISPLACED[0])
    ws = FakeWorksheet(rows)

    record(ws, "2026-12-14T19:32:00.000Z")  # 11:32 AM

    assert ws.row(2) == ["2026-12-14", "11:30 AM", "11:32 AM", "2", "2", "2026-W51"]
    for n in range(3, 11):
        assert ws.row(n) == [""] * 6, f"row {n} was written"
