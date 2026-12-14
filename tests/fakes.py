"""Test doubles for the external services the logger talks to (Sheets, the camera)."""

import re

_RANGE = re.compile(r"^([A-Z]+)(\d+)(?::([A-Z]+)(\d+))?$")


def _col_number(letters):
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n


class FakeWorksheet:
    """In-memory stand-in for a gspread Worksheet.

    Cells hold the strings that get_all_values() returns, as the real API
    does. Every write is recorded in `writes` as (range_name, values); an
    append_row call is recorded with range_name None, because the real API
    chooses the columns for it.
    """

    def __init__(self, rows):
        self._cells = {}
        for r, row in enumerate(rows, start=1):
            for c, value in enumerate(row, start=1):
                if value != "":
                    self._cells[(r, c)] = str(value)
        self.writes = []

    def get_all_values(self):
        if not self._cells:
            return []
        n_rows = max(r for r, _ in self._cells)
        n_cols = max(c for _, c in self._cells)
        return [
            [self._cells.get((r, c), "") for c in range(1, n_cols + 1)]
            for r in range(1, n_rows + 1)
        ]

    def update(self, values=None, range_name=None, value_input_option=None, **_):
        if isinstance(values, str):
            # Older (range_name, values) call order, which gspread 6 still accepts.
            values, range_name = range_name, values
        self.writes.append((range_name, values))
        m = _RANGE.match(range_name)
        first_row, first_col = int(m.group(2)), _col_number(m.group(1))
        for dr, row in enumerate(values):
            for dc, value in enumerate(row):
                self._set(first_row + dr, first_col + dc, value)

    def append_row(self, values, value_input_option=None, **_):
        self.writes.append((None, [values]))
        next_row = max((r for r, _ in self._cells), default=0) + 1
        for dc, value in enumerate(values):
            self._set(next_row, 1 + dc, value)

    def row(self, n, width=6):
        """Row n (1-based), columns A to the given width, as displayed strings."""
        return [self._cells.get((n, c), "") for c in range(1, width + 1)]

    def _set(self, r, c, value):
        if value in ("", None):
            self._cells.pop((r, c), None)
        else:
            self._cells[(r, c)] = str(value)


class FakeSDMClient:
    def get_credentials(self):
        return object()

    def get_camera_name(self, device_path, creds):
        return "Backyard"


class FakeClassifier:
    """Stands in for the RTSP capture + YAMNet step. `during_capture` runs
    while a capture is in progress, to simulate a request arriving then."""

    def __init__(self, label="Other Sound"):
        self.label = label
        self.captures = 0
        self.during_capture = None

    def classify(self, device_path, creds, timestamp):
        self.captures += 1
        if self.during_capture:
            hook, self.during_capture = self.during_capture, None
            hook()
        return self.label, "YAMNet: Silence (50%), dog_score=0%", ""


class FakeSheetLogger:
    """Records the rows that would be appended to Sheet1."""

    def __init__(self):
        self.rows = []
        self.fail_next_append = False

    def append_event(self, row):
        if self.fail_next_append:
            self.fail_next_append = False
            raise ConnectionError("Sheets API unavailable")
        self.rows.append(row)
        return object()

    def update_session(self, gc, timestamp_utc):
        pass
