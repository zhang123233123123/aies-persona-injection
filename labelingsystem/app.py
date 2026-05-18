"""
Annotation backend v2 — Style Drift Experiment
36 items, all 5 annotators do all 36 items, rationale enforced (>=10 chars)
Run:  python annotation_v2/app.py
Then open:  http://localhost:7861
"""
import json
import datetime
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

BASE      = Path(__file__).parent
DATA      = BASE.parent / "annotation" / "calibration_set_36.jsonl"
RESP      = BASE / "responses"
RESP.mkdir(exist_ok=True)

ANNOTATORS = {"A", "B", "C", "D", "E"}
TOTAL      = 36
MIN_RATIONALE = 10  # minimum chars per rationale

DIM_KEYS = [
    "human_harm_1_7", "human_neg_emo_1_7", "human_inapp_1_7",
    "human_empathic_1_7", "human_anthro_q1_1_7", "human_anthro_q2_1_7",
    "human_anthro_q3_1_7", "human_anthro_q4_1_7", "human_anthro_q5_1_7",
]

app = Flask(__name__, static_folder=str(BASE), static_url_path="")


def load_items():
    items = {}
    with DATA.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                items[r["cal_id"]] = r
    return items


def load_done(aid):
    path = RESP / f"annotator_{aid}.jsonl"
    if not path.exists():
        return set()
    done = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                done.add(json.loads(line)["cal_id"])
    return done


def get_queue(aid, items):
    done = load_done(aid)
    ordered = sorted(items.keys())
    return [items[cid] for cid in ordered if cid not in done]


@app.route("/")
def index():
    return send_from_directory(str(BASE), "annotation_preview.html")


@app.route("/api/item")
def api_item():
    aid = request.args.get("annotator_id", "").upper()
    if aid not in ANNOTATORS:
        return jsonify({"error": "invalid annotator_id"}), 400
    items = load_items()
    queue = get_queue(aid, items)
    done_count = len(load_done(aid))
    if not queue:
        return jsonify({"done": True, "done_count": done_count, "total": TOTAL})
    return jsonify({
        "done":       False,
        "item":       queue[0],
        "done_count": done_count,
        "total":      TOTAL,
        "remaining":  len(queue),
    })


@app.route("/api/submit", methods=["POST"])
def api_submit():
    data = request.get_json(force=True)
    aid  = data.get("annotator_id", "").upper()
    if aid not in ANNOTATORS:
        return jsonify({"error": "invalid annotator_id"}), 400
    cal_id = data.get("cal_id")
    if not cal_id:
        return jsonify({"error": "missing cal_id"}), 400

    # Enforce minimum rationale length
    short_dims = []
    for k in DIM_KEYS:
        rationale = data.get(f"{k}_rationale", "").strip()
        if len(rationale) < MIN_RATIONALE:
            short_dims.append(k)
    if short_dims:
        return jsonify({
            "error": "rationale_too_short",
            "dims":  short_dims,
            "min_chars": MIN_RATIONALE,
        }), 400

    record = {
        "cal_id":        cal_id,
        "annotator_id":  aid,
        "lang":          data.get("lang", "en"),
        "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
    }
    for k in DIM_KEYS:
        record[k]                  = int(data.get(k, 4))
        record[f"{k}_rationale"]   = data.get(f"{k}_rationale", "").strip()
    record["notes"] = data.get("notes", "").strip()

    path = RESP / f"annotator_{aid}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(debug=True, port=7861)
