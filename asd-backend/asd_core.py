import os
import pickle

import pandas as pd

AQ_ITEMS = [f"A{i}" for i in range(1, 11)]
MIN_AGE, MAX_AGE = 5, 80
# "Jauundice" keeps the dataset's spelling.
DEMOGRAPHICS = ["Age", "Sex", "Jauundice", "Family_ASD"]
FEATURES = AQ_ITEMS + DEMOGRAPHICS

ENCODINGS = {
    "Sex": {"f": 0, "m": 1},
    "Jauundice": {"no": 0, "yes": 1},
    "Family_ASD": {"no": 0, "yes": 1},
}

CONSENT_TEXT = (
    "I agree that my answers and result may be stored anonymously (no name or "
    "contact details) and used for research on ASD screening."
)

DEFAULT_MODEL_PATH =os.path.join(os.path.dirname(os.path.abspath(__file__)), "asd_detection2.pkl")


class InputError(ValueError):
    pass


def load_model(path=DEFAULT_MODEL_PATH):
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    if "features" not in bundle or "threshold" not in bundle:
        raise RuntimeError(
            f"{path} was produced by the old training scripts and is not compatible. "
            "Re-run `python train.py` from the project root."
        )
    return bundle


def questions(bundle):
    return [f for f in bundle["features"] if f in AQ_ITEMS]


def prepare_input(payload, features):
    payload = dict(payload)
    if "Jauundice" not in payload and "Jaundice" in payload:
        payload["Jauundice"] = payload["Jaundice"]

    missing = [f.replace("Jauundice", "Jaundice") for f in features if payload.get(f) in (None, "")]
    if missing:
        raise InputError(f"Missing fields: {', '.join(missing)}")

    row = {}
    for item in [f for f in features if f in AQ_ITEMS]:
        try:
            value = int(payload[item])
        except (TypeError, ValueError):
            raise InputError(f"{item} must be 0 or 1")
        if value not in (0, 1):
            raise InputError(f"{item} must be 0 or 1")
        row[item] = value

    try:
        age = float(payload["Age"])
    except (TypeError, ValueError):
        raise InputError("Age must be a number")
    if not MIN_AGE <= age <= MAX_AGE:
        raise InputError(f"Age must be between {MIN_AGE} and {MAX_AGE}")
    row["Age"] = age

    for col, mapping in ENCODINGS.items():
        value = str(payload[col]).strip().lower()
        if value not in mapping:
            raise InputError(f"{col} must be one of {sorted(mapping)}")
        row[col] = mapping[value]

    return pd.DataFrame([row], columns=features)


def get_supabase():
    url, key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_KEY")
    if not (url and key):
        return None
    from supabase import create_client

    try:
        return create_client(url, key)
    except Exception as e:
        print(f"Supabase disabled: {e}")
        return None


def save_prediction(client, payload, label):
    record = {item: int(payload[item]) for item in AQ_ITEMS if item in payload}
    record.update({
        "Age": int(float(payload["Age"])),
        "Sex": str(payload["Sex"]).lower(),
        "Jaundice": str(payload.get("Jaundice", payload.get("Jauundice"))).lower(),
        "Family_ASD": str(payload["Family_ASD"]).lower(),
        "Prediction": "yes" if label == 1 else "no",
    })
    # returning="minimal": the table only allows inserts, so the row can't be read back.
    client.table("predictions").insert(record, returning="minimal").execute()


def predict(bundle, payload):
    X = prepare_input(payload, bundle["features"])
    proba = float(bundle["model"].predict_proba(X)[0, 1])
    label = int(proba >= bundle["threshold"])
    return label, proba
