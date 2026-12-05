"""MediTrust — application web d'aide au diagnostic (Flask).

Lancement :  python app/app.py   puis ouvrir http://127.0.0.1:5000
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
B = joblib.load(ROOT / "models" / "meditrust.joblib")
MODEL, FEATS, MED = B["model"], B["features"], B["medians"]
T_LOW, T_HIGH = B["t_low"], B["t_high"]
GROUPS = {"Moyenne (mean)": [f for f in FEATS if f.startswith("mean")],
          "Erreur-type (se)": [f for f in FEATS if f.endswith("error")],
          "Pire valeur (worst)": [f for f in FEATS if f.startswith("worst")]}

app = Flask(__name__)


def diagnose(values: dict) -> dict:
    x = pd.DataFrame([[float(values[f]) for f in FEATS]], columns=FEATS)
    p = float(MODEL.predict_proba(x)[0, 1])
    if p < T_LOW:
        decision, css = "Bénigne", "benign"
    elif p > T_HIGH:
        decision, css = "Maligne", "malignant"
    else:
        decision, css = "Incertain — renvoi au médecin", "refer"
    # Explication locale par occlusion : remplacer chaque variable par la médiane d'entraînement
    Xo = pd.DataFrame(np.repeat(x.values, len(FEATS), 0), columns=FEATS)
    for i, f in enumerate(FEATS):
        Xo.iloc[i, i] = MED[f]
    contrib = p - MODEL.predict_proba(Xo)[:, 1]
    top = sorted(zip(FEATS, contrib, x.values[0]), key=lambda t: -abs(t[1]))[:8]
    out_of_range = [f for f in FEATS if not (B["q05"][f] * 0.5 <= x[f].item() <= B["q95"][f] * 1.5)]
    return {"probability": p, "decision": decision, "css": css,
            "confidence": max(p, 1 - p), "t_low": T_LOW, "t_high": T_HIGH,
            "explanation": [{"feature": f, "contribution": float(c), "value": float(v)} for f, c, v in top],
            "out_of_range": out_of_range}


@app.route("/", methods=["GET", "POST"])
def index():
    ex = request.args.get("example", type=int)
    if request.method == "POST":
        values = {f: request.form.get(f, MED[f]) for f in FEATS}
    elif ex is not None and 0 <= ex < len(B["examples"]):
        values = {f: B["examples"][ex][f] for f in FEATS}
    else:
        values = dict(MED)
    result = diagnose(values) if request.method == "POST" or ex is not None else None
    truth = None
    if ex is not None and 0 <= ex < len(B["examples"]):
        truth = "Maligne" if B["examples"][ex]["label"] else "Bénigne"
    max_c = max((abs(e["contribution"]) for e in result["explanation"]), default=1) if result else 1
    return render_template("index.html", groups=GROUPS, values=values, result=result,
                           n_examples=len(B["examples"]), ex=ex, truth=truth, max_c=max_c or 1)


@app.post("/api/predict")
def api_predict():
    data = request.get_json(force=True)
    missing = [f for f in FEATS if f not in data]
    if missing:
        return jsonify({"error": "variables manquantes", "missing": missing}), 400
    return jsonify(diagnose(data))


if __name__ == "__main__":
    app.run(debug=False, port=5000)
