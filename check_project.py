"""Reproducible simulation and end-to-end dashboard checks."""
import argparse
import json
import time

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals
from streamlit.testing.v1 import AppTest

import core
from quantum import BatchedVQC


def check_simulation():
    batched = BatchedVQC(iterations=20)
    rng = np.random.default_rng(100)
    x = rng.uniform(0, np.pi, (20, 4))
    y = np.arange(20) % 2
    weights = rng.random(batched.ansatz.num_parameters)
    circuit = QuantumCircuit(4)
    circuit.compose(batched.feature_map, inplace=True)
    circuit.compose(batched.ansatz, inplace=True)
    circuit.measure_all()
    bound = []
    for row in x:
        values = dict(zip(batched.feature_map.parameters, row))
        values.update(zip(batched.ansatz.parameters, weights))
        bound.append(circuit.assign_parameters(values))
    results = StatevectorSampler(seed=42).run(bound).result()
    reference = np.asarray([
        sum(count for outcome, count in r.data.meas.get_int_counts().items() if outcome % 2) / 1024
        for r in results
    ])
    actual = batched.probabilities(batched.feature_states(x), weights)[:, 1]
    assert np.array_equal(reference, actual)
    algorithm_globals.random_seed = 42
    original = VQC(feature_map=batched.feature_map, ansatz=batched.ansatz,
                   optimizer=COBYLA(maxiter=20), sampler=StatevectorSampler(seed=42))
    start = time.monotonic()
    original.fit(x, y)
    reference_seconds = time.monotonic() - start
    start = time.monotonic()
    batched.fit(x, y)
    batched_seconds = time.monotonic() - start
    assert np.allclose(original.weights, batched.weights, atol=1e-10)
    assert np.array_equal(original.predict(x), batched.predict(x))
    return {"sample_count": len(x), "optimizer_iterations": 20,
            "max_probability_error": float(np.abs(reference - actual).max()),
            "max_weight_error": float(np.abs(original.weights - batched.weights).max()),
            "prediction_agreement": 1.0, "reference_seconds": reference_seconds,
            "batched_seconds": batched_seconds}


def check_dashboard(use_groq):
    app = AppTest.from_file(str(core.ROOT / "app.py"), default_timeout=240).run()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Check a message", "Results"]
    assert len(app.dataframe) >= 2
    app.text_area[0].set_value("Your delivery has been delayed. Please check your order status.")
    app.text_area[1].set_value("Your parcel is running late. Please check the status of your order.")
    app.button[1].click().run()
    assert not app.exception
    predictions = app.dataframe[0].value
    assert set(predictions.Model) == {"Logistic Regression", "SVM", "QSVC", "VQC"}
    assert {"Original", "Reworded", "Reworded (hardened)"}.issubset(predictions.columns)
    for col in ("Original", "Reworded", "Reworded (hardened)"):
        assert set(predictions[col]).issubset({"SPAM", "ham"})
    app.text_area[1].set_value("")
    app.button[1].click().run()
    assert not app.exception
    assert set(app.dataframe[0].value.columns) == {"Model", "Family", "Original"}
    report = {"results_tab": "passed", "original_and_rewrite_predictions": "passed",
              "hardened_predictions": "passed", "original_only_prediction": "passed"}
    if use_groq:
        app.button[0].click().run()
        assert not app.exception and not app.error
        assert app.text_area[1].value.strip()
        assert app.text_area[1].value != app.text_area[0].value
        app.button[1].click().run()
        assert not app.exception
        assert len(app.dataframe[0].value) == 4
        report["live_groq_rewrite_and_prediction"] = "passed"
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groq", action="store_true", help="also test the live Groq rewrite button")
    args = parser.parse_args()
    report = {"simulation": check_simulation(), "dashboard": check_dashboard(args.groq)}
    path = core.OUT_DIR / "followup" / "checks.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
