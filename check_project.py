"""Reproducible simulation and end-to-end dashboard checks."""
import argparse
import json
import time

import numpy as np
import httpx
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.utils import algorithm_globals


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


def check_api(base_url, generate):
    """Exercise the running Next.js proxy and compare a replay with measured predictions."""
    with httpx.Client(base_url=base_url, timeout=150) as client:
        home = client.get("/")
        home.raise_for_status()
        assert "SignalLab" in home.text
        status = client.get("/api/status").raise_for_status().json()
        assert status["state"] == "ready", status["state"]
        study = client.get("/api/study").raise_for_status().json()
        assert len(study["runs"]) == 36 and len(study["control"]) == 9
        assert len(study["summary"]) == 12
        assert client.post("/api/compare", json={"original": "   "}).status_code == 422
        samples = json.loads((core.ROOT / "web/app/examples.json").read_text())
        for case in samples:
            pair = {"original": case["original"], "rewrite": case["styles"][case["style"]]}
            live = client.post("/api/compare", json=pair).raise_for_status().json()
            assert live["rows"] == case["rows"], case["id"]
            if live["review"]:
                assert min(live["review"]["forward"], live["review"]["reverse"]) >= 0.5
        single = client.post("/api/compare", json={"original": "The bus is running late."})
        assert all(row["rewrite"] is None for row in single.raise_for_status().json()["rows"])
        report = {"sample_pairs": len(samples), "original_only": "passed", "experiments": "passed"}
        if generate:
            sms = "Your delivery has been delayed. Please check your order status."
            response = client.post("/api/rewrite", json={"original": sms, "style": "formal"})
            generated = response.raise_for_status().json()
            assert generated["versions"] and all(sms != v for v in generated["versions"].values())
            report["live_generator"] = generated["model"]
        return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--generate", action="store_true", help="test the configured SMS generator")
    args = parser.parse_args()
    print(json.dumps({"simulation": check_simulation(), "dashboard": check_api(args.url, args.generate)}, indent=2))


if __name__ == "__main__":
    main()
