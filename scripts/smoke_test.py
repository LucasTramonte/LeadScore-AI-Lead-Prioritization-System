"""Post-deploy smoke test: health + one valid score + one rejected payload. Stdlib only."""
import importlib.util
import json
import os
import sys
import urllib.error
import urllib.request

# Load constants.py directly so the smoke test needs no third-party packages.
_spec = importlib.util.spec_from_file_location(
    "constants", os.path.join(os.path.dirname(__file__), "..", "src", "core", "constants.py")
)
C = importlib.util.module_from_spec(_spec)
sys.modules["constants"] = C
_spec.loader.exec_module(C)

URL = os.getenv("LEADSCORE_API_URL", "http://127.0.0.1:8000")
KEY = os.getenv("LEADSCORE_API_KEY", "")


def call(path, payload=None):
    headers = {"Content-Type": "application/json", **({"X-API-Key": KEY} if KEY else {})}
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(URL + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, None


lead = {f: C.NUMERIC_RANGES[f]["min"] for f in C.NUMERIC_FEATURES}
lead.update({f: 0 for f in C.BINARY_FEATURES})
lead.update({f: C.CATEGORICAL_VALUES[f][0] for f in C.CATEGORICAL_FEATURES})

assert call("/health")[0] == 200, "health"
status, body = call("/score/lead", lead)
assert status == 200 and 0 <= body["conversion_probability"] <= 1, (status, body)
assert call("/score/lead", {**lead, "emails_enviados": -1})[0] == 422, "invalid input must be rejected"
print("smoke test passed")
