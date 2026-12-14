import base64
import json
import logging
import math
import os
import subprocess
import tempfile
import threading
from collections import OrderedDict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import gspread
import requests as req_lib
from flask import Flask, request
from google.auth.transport.requests import Request as AuthRequest
from google.cloud import secretmanager, storage
from google.oauth2.credentials import Credentials

from yamnet_classify import is_dog_barking

# ---------------------------------------------------------------------------
# GCP project and OAuth credentials (from environment / Cloud Run config)
# ---------------------------------------------------------------------------
GCP_PROJECT_ID = os.environ.get("GCP_PROJECT_ID")
DEVICE_ACCESS_PROJECT_ID = os.environ.get("DEVICE_ACCESS_PROJECT_ID")
OAUTH_CLIENT_ID = os.environ.get("OAUTH_CLIENT_ID")
OAUTH_CLIENT_SECRET = os.environ.get("OAUTH_CLIENT_SECRET")

# ---------------------------------------------------------------------------
# Google Sheets configuration
# ---------------------------------------------------------------------------
SPREADSHEET_ID = os.environ.get("SPREADSHEET_ID")
SHEET_NAME = os.environ.get("SHEET_NAME", "Sheet1")
SUMMARY_SHEET_NAME = "Summary"

# ---------------------------------------------------------------------------
# Audio capture and classification
# ---------------------------------------------------------------------------
# Cloud Storage bucket for permanent WAV clips of confirmed dog barking
AUDIO_BUCKET = os.environ.get("AUDIO_BUCKET", "dogbark-audio-clips")
# Duration of RTSP audio capture per sound event
AUDIO_CAPTURE_SECONDS = 8
# Sample rate for FFmpeg output and YAMNet input
AUDIO_SAMPLE_RATE = 16000
# Max time to wait for FFmpeg before killing the process
FFMPEG_TIMEOUT_SECONDS = 30
# RTSP stream URLs can expire; retry with a fresh URL on failure
RTSP_RETRY_ATTEMPTS = 2

# ---------------------------------------------------------------------------
# Session tracking (Summary tab)
# ---------------------------------------------------------------------------
# Timezone for local time display on the Summary sheet
LOCAL_TZ = ZoneInfo("America/Los_Angeles")
# If two bark events are less than this many minutes apart, they belong
# to the same barking session; otherwise a new session row is created
SESSION_GAP_MINUTES = 5

# ---------------------------------------------------------------------------
# Duplicate deliveries
# ---------------------------------------------------------------------------
# How many recent event IDs to remember when skipping Pub/Sub redeliveries
RECENT_EVENTS_MAX = 1000

# ---------------------------------------------------------------------------
# SDM API
# ---------------------------------------------------------------------------
SDM_BASE_URL = "https://smartdevicemanagement.googleapis.com/v1"
TOKEN_URI = "https://oauth2.googleapis.com/token"
SECRET_NAME = "nest-oauth-refresh-token"

# SDM event type keys
SOUND_EVENT_KEY = "sdm.devices.events.CameraSound.Sound"
MOTION_EVENT_KEY = "sdm.devices.events.CameraMotion.Motion"
PERSON_EVENT_KEY = "sdm.devices.events.CameraPerson.Person"

# Only these event types are logged to the sheet
TRACKED_EVENTS = {SOUND_EVENT_KEY, MOTION_EVENT_KEY, PERSON_EVENT_KEY}

# Readable labels for non-sound events
EVENT_LABELS = {
    MOTION_EVENT_KEY: "Motion Detected",
    PERSON_EVENT_KEY: "Person Detected",
}

# ---------------------------------------------------------------------------
# Flask app and logging
# ---------------------------------------------------------------------------
app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nest_bark_logger")


# ===========================================================================
# SDMClient -- handles all Smart Device Management API interactions
# ===========================================================================
class SDMClient:
    """Manages OAuth credentials and SDM API calls for Nest camera devices."""

    def __init__(self):
        self._device_name_cache = {}

    def _get_refresh_token(self):
        client = secretmanager.SecretManagerServiceClient()
        name = f"projects/{GCP_PROJECT_ID}/secrets/{SECRET_NAME}/versions/latest"
        response = client.access_secret_version(request={"name": name})
        return response.payload.data.decode("UTF-8").strip()

    def get_credentials(self):
        """Build and refresh OAuth2 credentials from the stored refresh token."""
        refresh_token = self._get_refresh_token()
        creds = Credentials(
            token=None,
            refresh_token=refresh_token,
            token_uri=TOKEN_URI,
            client_id=OAUTH_CLIENT_ID,
            client_secret=OAUTH_CLIENT_SECRET,
        )
        creds.refresh(AuthRequest())
        return creds

    def get_sheets_credentials(self):
        """Build OAuth2 credentials scoped for the Google Sheets API."""
        refresh_token = self._get_refresh_token()
        creds = Credentials(
            token=None,
            refresh_token=refresh_token,
            token_uri=TOKEN_URI,
            client_id=OAUTH_CLIENT_ID,
            client_secret=OAUTH_CLIENT_SECRET,
            scopes=["https://www.googleapis.com/auth/spreadsheets"],
        )
        creds.refresh(AuthRequest())
        return creds

    def _headers(self, creds):
        return {"Authorization": f"Bearer {creds.token}", "Content-Type": "application/json"}

    def _execute_command(self, device_path, command, params, creds):
        url = f"{SDM_BASE_URL}/{device_path}:executeCommand"
        body = {"command": command, "params": params}
        return req_lib.post(url, headers=self._headers(creds), json=body)

    def get_camera_name(self, device_path, creds):
        """Resolve a device path to a human-readable name via the Info trait."""
        if device_path in self._device_name_cache:
            return self._device_name_cache[device_path]

        url = f"{SDM_BASE_URL}/{device_path}"
        resp = req_lib.get(url, headers=self._headers(creds))
        if resp.status_code == 200:
            traits = resp.json().get("traits", {})
            custom_name = traits.get("sdm.devices.traits.Info", {}).get("customName", "")
            name = custom_name if custom_name else device_path.split("/")[-1][:8]
        else:
            name = device_path.split("/")[-1][:8]

        self._device_name_cache[device_path] = name
        return name

    def generate_rtsp_stream(self, device_path, creds):
        """Request an RTSP live stream URL from the camera.
        Returns (rtsp_url, stream_extension_token) or (None, None) on failure.
        The stream_extension_token is needed to stop the stream later.
        """
        resp = self._execute_command(
            device_path,
            "sdm.devices.commands.CameraLiveStream.GenerateRtspStream",
            {},
            creds,
        )
        if resp.status_code != 200:
            logger.warning("GenerateRtspStream failed: %s %s", resp.status_code, resp.text)
            return None, None

        results = resp.json().get("results", {})
        rtsp_url = results.get("streamUrls", {}).get("rtspUrl", "")
        extension_token = results.get("streamExtensionToken", "")
        if not rtsp_url:
            logger.warning("No RTSP URL in response")
            return None, None
        logger.info("RTSP stream generated, expires at %s", results.get("expiresAt", "unknown"))
        return rtsp_url, extension_token

    def stop_rtsp_stream(self, device_path, extension_token, creds):
        """Stop an active RTSP stream using its extension token."""
        if not extension_token:
            return
        resp = self._execute_command(
            device_path,
            "sdm.devices.commands.CameraLiveStream.StopRtspStream",
            {"streamExtensionToken": extension_token},
            creds,
        )
        if resp.status_code == 200:
            logger.info("RTSP stream stopped")
        else:
            logger.warning("StopRtspStream failed: %s %s", resp.status_code, resp.text)


# ===========================================================================
# AudioClassifier -- captures camera audio and classifies with YAMNet
# ===========================================================================
class AudioClassifier:
    """Captures audio from a Nest camera RTSP stream and classifies it."""

    def __init__(self, sdm_client):
        self._sdm = sdm_client

    def _capture_wav(self, rtsp_url):
        """Use FFmpeg to record audio from an RTSP stream as a 16 kHz mono WAV.
        Returns the path to the WAV file, or None on failure.
        """
        wav_fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(wav_fd)

        cmd = [
            "ffmpeg", "-y",
            "-rtsp_transport", "tcp",
            "-i", rtsp_url,
            "-t", str(AUDIO_CAPTURE_SECONDS),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", str(AUDIO_SAMPLE_RATE),
            "-ac", "1",
            wav_path,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=FFMPEG_TIMEOUT_SECONDS)
            if proc.returncode != 0:
                stderr = proc.stderr.decode(errors="replace")
                error_lines = [l for l in stderr.split("\n") if "error" in l.lower() or "fail" in l.lower() or "404" in l or "Unrecognized" in l]
                logger.warning("FFmpeg exit code %d: %s", proc.returncode, " | ".join(error_lines) if error_lines else stderr[-300:])
                os.unlink(wav_path)
                return None
        except subprocess.TimeoutExpired:
            logger.warning("FFmpeg timed out after %ds", FFMPEG_TIMEOUT_SECONDS)
            os.unlink(wav_path)
            return None

        return wav_path

    @staticmethod
    def _upload_to_gcs(wav_path, timestamp):
        """Upload a WAV file to Cloud Storage and return the permanent URL."""
        safe_ts = timestamp.replace(":", "-").replace(".", "-")
        blob_name = f"barks/{safe_ts}.wav"
        client = storage.Client()
        bucket = client.bucket(AUDIO_BUCKET)
        blob = bucket.blob(blob_name)
        blob.upload_from_filename(wav_path, content_type="audio/wav")
        return f"https://storage.googleapis.com/{AUDIO_BUCKET}/{blob_name}"

    def classify(self, device_path, creds, timestamp):
        """Capture audio from the camera and classify the sound.
        Retries with a fresh RTSP URL if the first attempt fails (e.g. 404 from expired token).
        Returns (event_label, notes, audio_url).
        """
        wav_path = None
        extension_token = None

        for attempt in range(RTSP_RETRY_ATTEMPTS):
            rtsp_url, extension_token = self._sdm.generate_rtsp_stream(device_path, creds)
            if rtsp_url is None:
                logger.warning("RTSP stream generation failed (attempt %d/%d)", attempt + 1, RTSP_RETRY_ATTEMPTS)
                continue

            wav_path = self._capture_wav(rtsp_url)
            if wav_path is not None:
                logger.info("Audio captured successfully on attempt %d", attempt + 1)
                break
            logger.warning("FFmpeg capture failed (attempt %d/%d), stopping stream and retrying", attempt + 1, RTSP_RETRY_ATTEMPTS)
            self._sdm.stop_rtsp_stream(device_path, extension_token, creds)
            extension_token = None

        try:
            if wav_path is None:
                return "Sound Detected", "Audio capture failed after retries", ""

            is_dog, top_class, top_conf, dog_conf, dog_windows = is_dog_barking(wav_path)
            notes = f"YAMNet: {top_class} ({top_conf:.0%}), dog_score={dog_conf:.0%}, dog_windows={dog_windows}"
            logger.info(
                "YAMNet result: is_dog=%s, top=%s (%.2f), dog_score=%.2f, dog_windows=%d",
                is_dog, top_class, top_conf, dog_conf, dog_windows,
            )

            audio_url = ""
            if is_dog:
                label = "Dog Barking"
                try:
                    audio_url = self._upload_to_gcs(wav_path, timestamp)
                    logger.info("Uploaded bark audio: %s", audio_url)
                except Exception:
                    logger.exception("Failed to upload audio to GCS")
            else:
                label = "Other Sound"

            return label, notes, audio_url
        finally:
            if wav_path and os.path.exists(wav_path):
                os.unlink(wav_path)
            self._sdm.stop_rtsp_stream(device_path, extension_token, creds)


# ===========================================================================
# SheetLogger -- writes events and sessions to Google Sheets
# ===========================================================================
class SheetLogger:
    """Manages all Google Sheets operations: raw event log and summary sessions."""

    def __init__(self, sdm_client):
        self._sdm = sdm_client

    def _get_client(self):
        creds = self._sdm.get_sheets_credentials()
        return gspread.authorize(creds)

    def append_event(self, row_data):
        """Append a row to the raw events sheet. Returns the gspread client for reuse."""
        gc = self._get_client()
        sheet = gc.open_by_key(SPREADSHEET_ID).worksheet(SHEET_NAME)
        sheet.append_row(row_data, value_input_option="USER_ENTERED")
        logger.info("Appended row to sheet: %s", row_data)
        return gc

    # -- Summary tab -----------------------------------------------------------

    def _ensure_summary_sheet(self, spreadsheet):
        """Create the Summary worksheet with headers, formulas, and charts if missing."""
        try:
            spreadsheet.worksheet(SUMMARY_SHEET_NAME)
            return
        except gspread.exceptions.WorksheetNotFound:
            pass

        ws = spreadsheet.add_worksheet(title=SUMMARY_SHEET_NAME, rows=1000, cols=12)

        headers = [[
            "Date", "Start Time", "End Time", "Duration (min)", "Bark Count", "Week",
            "", "Date", "Minutes", "", "Week", "Minutes",
        ]]
        ws.update("A1:L1", headers, value_input_option="USER_ENTERED")
        ws.format("A1:L1", {"textFormat": {"bold": True}})

        # Daily aggregation formulas (H:I)
        ws.update("H2", [['=IFERROR(SORT(UNIQUE(FILTER(A2:A, A2:A<>""))),"")']],
                  value_input_option="USER_ENTERED")
        ws.update("I2", [['=ARRAYFORMULA(IF(H2:H="","",SUMIF(A$2:A,H2:H,D$2:D)))']],
                  value_input_option="USER_ENTERED")

        # Weekly aggregation formulas (K:L)
        ws.update("K2", [['=IFERROR(SORT(UNIQUE(FILTER(F2:F, F2:F<>""))),"")']],
                  value_input_option="USER_ENTERED")
        ws.update("L2", [['=ARRAYFORMULA(IF(K2:K="","",SUMIF(F$2:F,K2:K,D$2:D)))']],
                  value_input_option="USER_ENTERED")

        self._create_charts(spreadsheet, ws)
        logger.info("Created Summary sheet with headers, formulas, and charts")

    @staticmethod
    def _create_charts(spreadsheet, summary_ws):
        """Embed daily and weekly bark-minutes column charts on the Summary sheet."""
        sid = summary_ws.id

        def _chart_request(title, anchor_row, domain_col, series_col):
            return {
                "addChart": {
                    "chart": {
                        "position": {"overlayPosition": {
                            "anchorCell": {"sheetId": sid, "rowIndex": anchor_row, "columnIndex": 7},
                        }},
                        "spec": {
                            "title": title,
                            "basicChart": {
                                "chartType": "COLUMN",
                                "legendPosition": "NO_LEGEND",
                                "axis": [
                                    {"position": "BOTTOM_AXIS", "title": title.split()[0]},
                                    {"position": "LEFT_AXIS", "title": "Minutes"},
                                ],
                                "domains": [{"domain": {"sourceRange": {"sources": [{
                                    "sheetId": sid, "startRowIndex": 0, "endRowIndex": 500,
                                    "startColumnIndex": domain_col, "endColumnIndex": domain_col + 1,
                                }]}}}],
                                "series": [{"series": {"sourceRange": {"sources": [{
                                    "sheetId": sid, "startRowIndex": 0, "endRowIndex": 500,
                                    "startColumnIndex": series_col, "endColumnIndex": series_col + 1,
                                }]}}, "targetAxis": "LEFT_AXIS"}],
                                "headerCount": 1,
                            },
                        },
                    }
                }
            }

        spreadsheet.batch_update({"requests": [
            _chart_request("Daily Bark Minutes", anchor_row=3, domain_col=7, series_col=8),
            _chart_request("Weekly Bark Minutes", anchor_row=20, domain_col=10, series_col=11),
        ]})

    @staticmethod
    def _utc_to_local(utc_str):
        utc_str = utc_str.replace("Z", "+00:00")
        return datetime.fromisoformat(utc_str).astimezone(LOCAL_TZ)

    def update_session(self, gc, timestamp_utc):
        """Track barking sessions on the Summary sheet.
        Groups bark events into sessions separated by gaps of SESSION_GAP_MINUTES.
        """
        spreadsheet = gc.open_by_key(SPREADSHEET_ID)
        self._ensure_summary_sheet(spreadsheet)
        self.record_bark(spreadsheet.worksheet(SUMMARY_SHEET_NAME), timestamp_utc)

    def record_bark(self, ws, timestamp_utc):
        """Add one bark to the Summary worksheet's session rows (columns A-F)."""
        local_dt = self._utc_to_local(timestamp_utc)
        local_time = local_dt.strftime("%-I:%M %p")

        # Find the last session by column A alone: the helper formulas, or
        # rows an older version wrote to K:P, can run further down the sheet.
        all_values = ws.get_all_values()
        last_row_idx = 1
        for idx, row in enumerate(all_values[1:], start=2):
            if row and row[0]:
                last_row_idx = idx
        last_row = all_values[last_row_idx - 1] if last_row_idx > 1 else None
        bounds = self._session_bounds(last_row) if last_row else None

        if bounds and (local_dt - bounds[1]).total_seconds() / 60.0 < SESSION_GAP_MINUTES:
            row_idx = last_row_idx
            duration = max(1, math.ceil((local_dt - bounds[0]).total_seconds() / 60.0))
            bark_count = int(last_row[4]) + 1 if last_row[4].isdigit() else 2
            values = [last_row[0], last_row[1], local_time, duration, bark_count, last_row[5]]
            logger.info(
                "Extended session: %s %s-%s (%d min, %d barks)",
                last_row[0], last_row[1], local_time, duration, bark_count,
            )
        else:
            row_idx = last_row_idx + 1
            iso_year, iso_week, _ = local_dt.isocalendar()
            values = [local_dt.strftime("%Y-%m-%d"), local_time, local_time, 1, 1, f"{iso_year}-W{iso_week:02d}"]
            logger.info("New session: %s %s", values[0], local_time)

        # Write an explicit range: append_row lets the Sheets API choose the
        # columns, and it put sessions in K:P instead of A:F.
        ws.update(
            range_name=f"A{row_idx}:F{row_idx}",
            values=[values],
            value_input_option="USER_ENTERED",
        )

    @staticmethod
    def _session_bounds(row):
        """Return a session row's (start, end) as local datetimes, or None if unreadable.
        The row's date is the day the session started, so an end time earlier
        than the start time means the session ran past midnight.
        """
        try:
            start = datetime.strptime(f"{row[0]} {row[1]}", "%Y-%m-%d %I:%M %p").replace(tzinfo=LOCAL_TZ)
            end = datetime.strptime(f"{row[0]} {row[2]}", "%Y-%m-%d %I:%M %p").replace(tzinfo=LOCAL_TZ)
        except (ValueError, IndexError):
            return None
        if end < start:
            end += timedelta(days=1)
        return start, end


# ===========================================================================
# RecentEvents -- skips Pub/Sub redeliveries of an event already handled
# ===========================================================================
class RecentEvents:
    """Event IDs this container has handled or is handling.

    Pub/Sub delivers at least once, and redelivers when a sound event's
    audio capture runs past the ack deadline, so the same event can arrive
    several times, even while its first delivery is still being processed.
    The service runs as a single instance, so an in-memory set catches them.
    """

    def __init__(self, max_size=RECENT_EVENTS_MAX):
        self._lock = threading.Lock()
        self._ids = OrderedDict()
        self._max_size = max_size

    def claim(self, key):
        """Remember key and return True, or return False if it was already claimed."""
        with self._lock:
            if key in self._ids:
                return False
            self._ids[key] = None
            if len(self._ids) > self._max_size:
                self._ids.popitem(last=False)
            return True

    def release(self, key):
        """Forget key, so a later delivery of it is processed."""
        with self._lock:
            self._ids.pop(key, None)


# ===========================================================================
# Module-level instances (created once per container cold start)
# ===========================================================================
sdm_client = SDMClient()
audio_classifier = AudioClassifier(sdm_client)
sheet_logger = SheetLogger(sdm_client)
recent_events = RecentEvents()


# ===========================================================================
# Event processing pipeline
# ===========================================================================
def process_sdm_event(envelope):
    """Parse a Pub/Sub push message and route the SDM event to the appropriate handler."""
    message = envelope.get("message", {})
    if not message:
        logger.warning("No message in envelope")
        return

    data_b64 = message.get("data", "")
    if not data_b64:
        logger.warning("No data in message")
        return

    payload = json.loads(base64.b64decode(data_b64).decode("utf-8"))
    logger.info("Received SDM event: %s", json.dumps(payload, indent=2))

    resource_update = payload.get("resourceUpdate", {})
    if not resource_update:
        return

    device_path = resource_update.get("name", "")
    events = resource_update.get("events", {})
    timestamp = payload.get("timestamp", "")

    if not events:
        return

    creds = sdm_client.get_credentials()

    for event_key, event_data in events.items():
        if event_key not in TRACKED_EVENTS:
            continue

        event_id = event_data.get("eventId", "")
        claim = (event_key, event_id)
        if event_id and not recent_events.claim(claim):
            logger.info("Skipping repeat delivery of %s %s", event_key, event_id)
            continue

        try:
            _log_event(device_path, event_key, event_data, timestamp, creds)
        except Exception:
            # Forget the event so Pub/Sub's retry of this failed delivery is handled.
            if event_id:
                recent_events.release(claim)
            raise


def _log_event(device_path, event_key, event_data, timestamp, creds):
    """Classify one SDM event if it is a sound, then log it to the sheet."""
    camera_name = sdm_client.get_camera_name(device_path, creds)

    audio_url = ""
    notes = ""
    if event_key == SOUND_EVENT_KEY:
        event_label, notes, audio_url = audio_classifier.classify(device_path, creds, timestamp)
    else:
        event_label = EVENT_LABELS.get(event_key, event_key)

    row = [
        timestamp, camera_name, event_label,
        event_data.get("eventId", ""), event_data.get("eventSessionId", ""),
        audio_url, notes,
    ]
    gc = sheet_logger.append_event(row)
    logger.info("Logged %s from %s at %s", event_label, camera_name, timestamp)

    if event_label == "Dog Barking":
        try:
            sheet_logger.update_session(gc, timestamp)
        except Exception:
            logger.exception("Failed to update summary session")


# ===========================================================================
# Flask routes
# ===========================================================================
@app.route("/", methods=["POST"])
def handle_pubsub_push():
    """Receive Pub/Sub push messages containing SDM events."""
    envelope = request.get_json(silent=True)
    if not envelope:
        return "Bad Request: no JSON body", 400

    try:
        process_sdm_event(envelope)
    except Exception:
        logger.exception("Error processing event")
        return "Internal Server Error", 500

    return "OK", 200


@app.route("/", methods=["GET"])
def health_check():
    """Health check endpoint for Cloud Run."""
    return "Nest Bark Logger is running", 200


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), debug=True)
