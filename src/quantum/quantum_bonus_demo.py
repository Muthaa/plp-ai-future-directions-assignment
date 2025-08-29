try:
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import Aer
    HAVE_QISKIT = True
except Exception:
    HAVE_QISKIT = False

def main():
    if not HAVE_QISKIT:
        print("Qiskit not installed or Aer backend missing. Install `qiskit` to run this demo.")
        return
    # Simple 2-qubit circuit: create entanglement and measure
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0,1],[0,1])

    sim = Aer.get_backend('aer_simulator')
    tq = transpile(qc, sim)
    result = sim.run(tq, shots=1024).result()
    counts = result.get_counts()
    print("Counts:", counts)
    print("Note: Grover/QAOA can accelerate certain search/optimization structures (QUBO),")
    print("which could map to route optimization or molecule conformation spaces in drug discovery.")

if __name__ == "__main__":
    main()
