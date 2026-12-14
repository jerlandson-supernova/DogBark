"""What the real gspread library sends to the Sheets API when a bark is recorded.

The other Summary tests use a fake worksheet. These run the real gspread
client against a stand-in for the HTTP API, so they also catch a gspread
upgrade that changes what our calls send (requirements.txt is unpinned).
"""

import json
from urllib.parse import parse_qs, unquote, urlparse

import gspread
import requests
from requests.adapters import BaseAdapter

from nest_dog_bark_logger import SheetLogger
from test_summary_sessions import HEADER, MISPLACED, summary_row

SPREADSHEET_ID = "test-spreadsheet"


class SheetsAPI(BaseAdapter):
    """Answers Sheets API requests for a spreadsheet with one Summary tab,
    and records every request as (method, path, query, json body)."""

    def __init__(self, summary_rows):
        super().__init__()
        self.summary_rows = summary_rows
        self.requests = []

    def send(self, request, **kwargs):
        url = urlparse(request.url)
        path = unquote(url.path)
        body = json.loads(request.body) if request.body else None
        self.requests.append((request.method, path, parse_qs(url.query), body))

        if path == f"/v4/spreadsheets/{SPREADSHEET_ID}":
            payload = {
                "spreadsheetId": SPREADSHEET_ID,
                "properties": {"title": "DogBark"},
                "sheets": [{"properties": {
                    "sheetId": 1, "title": "Summary", "index": 0, "sheetType": "GRID",
                    "gridProperties": {"rowCount": 1000, "columnCount": 16},
                }}],
            }
        elif request.method == "GET":
            payload = {"range": "Summary!A1:P1000", "majorDimension": "ROWS", "values": self.summary_rows}
        else:
            payload = {"spreadsheetId": SPREADSHEET_ID}

        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(payload).encode()
        response.headers["Content-Type"] = "application/json"
        response.url, response.request = request.url, request
        return response

    def close(self):
        pass

    def writes(self):
        return [r for r in self.requests if r[0] != "GET"]


def summary_tab(api):
    session = requests.Session()
    session.mount("https://", api)
    return gspread.Client(auth=None, session=session).open_by_key(SPREADSHEET_ID).worksheet("Summary")


def test_new_session_is_sent_as_a_values_update_of_A_to_F():
    api = SheetsAPI([HEADER])

    SheetLogger(sdm_client=None).record_bark(summary_tab(api), "2026-04-18T18:06:43.705Z")

    [(method, path, query, body)] = api.writes()
    assert method == "PUT"
    assert path.startswith(f"/v4/spreadsheets/{SPREADSHEET_ID}/values/")
    assert path.endswith("Summary'!A2:F2")
    assert query == {"valueInputOption": ["USER_ENTERED"]}
    assert body["values"] == [["2026-04-18", "11:06 AM", "11:06 AM", 1, 1, "2026-W16"]]


def test_extending_a_session_on_the_live_sheet_layout_updates_its_row():
    # The production Summary tab: old sessions in K:P, one new session in A2.
    rows = [HEADER] + [summary_row(misplaced_k_to_p=r) for r in MISPLACED]
    rows[1] = summary_row(["2026-12-14", "11:30 AM", "11:30 AM", "1", "1", "2026-W51"],
                          ["2026-12-14", "1", "", "2026-W51", "1"],
                          misplaced_k_to_p=MISPLACED[0])
    api = SheetsAPI(rows)

    SheetLogger(sdm_client=None).record_bark(summary_tab(api), "2026-12-14T19:32:00.000Z")

    [(method, path, _, body)] = api.writes()
    assert method == "PUT"
    assert path.endswith("Summary'!A2:F2")
    assert body["values"] == [["2026-12-14", "11:30 AM", "11:32 AM", 2, 2, "2026-W51"]]
