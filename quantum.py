"""Batched statevector simulation for the project's four-qubit VQC.

The circuit, class interpretation, seeded 1024-shot measurements and
cross-entropy objective match the Qiskit VQC configuration in core.py.
The input feature states are calculated once, then the same ansatz unitary
is applied to all states for each optimiser evaluation.
"""
import numpy as np
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.quantum_info import Operator, Statevector
from qiskit_machine_learning.optimizers import COBYLA
from threadpoolctl import threadpool_limits


class BatchedVQC:
    def __init__(self, qubits=4, reps=2, iterations=150, seed=42, shots=1024):
        self.feature_map = zz_feature_map(qubits, reps=reps)
        self.ansatz = real_amplitudes(qubits, reps=reps)
        self.iterations = iterations
        self.seed = seed
        self.shots = shots
        self.uniforms = np.random.default_rng(seed).random(shots)

    def feature_states(self, x):
        return np.asarray([
            Statevector.from_instruction(self.feature_map.assign_parameters(row)).data
            for row in np.asarray(x)
        ])

    def probabilities(self, states, weights):
        unitary = Operator(self.ansatz.assign_parameters(weights)).data
        probabilities = np.abs(states @ unitary.T) ** 2
        cumulative = np.cumsum(probabilities, axis=1)
        cumulative[:, -1] = 1.0
        # Qiskit seeds each bound circuit with the same seed. Sampling the
        # cumulative distribution reproduces the seeded measurement indices.
        samples = np.asarray([
            np.searchsorted(row, self.uniforms, side="right") for row in cumulative
        ])
        spam = (samples % 2).mean(axis=1)
        return np.column_stack((1 - spam, spam))

    def fit(self, x, y):
        states = self.feature_states(x)
        y = np.asarray(y, dtype=int)
        initial = np.random.default_rng(self.seed).random(self.ansatz.num_parameters)

        def objective(weights):
            selected = self.probabilities(states, weights)[np.arange(len(y)), y]
            return -np.log2(np.clip(selected, 1e-10, None)).mean()

        with threadpool_limits(limits=1):
            self.weights = COBYLA(maxiter=self.iterations).minimize(objective, initial).x
        return self

    def predict_proba(self, x):
        with threadpool_limits(limits=1):
            return self.probabilities(self.feature_states(x), self.weights)

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)
