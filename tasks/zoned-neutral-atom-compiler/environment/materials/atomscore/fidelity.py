"""Fidelity model (FORMAT.md, "Fidelity"): F = F_1q * F_2q * F_idle * F_transfer * F_coherence."""


def components(arch, trace, duration=None):
    """The five factors and the product for an executed program; `duration` defaults to the computed makespan."""
    d = trace.makespan if duration is None else duration
    f_1q = arch.f_1q ** trace.oneq
    f_2q = arch.f_cz ** trace.cz
    f_idle = arch.f_idle ** trace.idle_exposures
    f_transfer = arch.f_transfer ** (trace.picks + trace.drops)
    f_coherence = 1.0
    for q in range(trace.n_qubits):
        busy = (arch.t_pulse * trace.pulse_exposure[q] + arch.t_1q * trace.oneq_per_qubit[q]
                + arch.t_transfer * trace.transfers_per_qubit[q])
        f_coherence *= max(0.0, 1.0 - (d - busy) / arch.coherence_time)
    return {
        'f_1q': f_1q,
        'f_2q': f_2q,
        'f_idle': f_idle,
        'f_transfer': f_transfer,
        'f_coherence': f_coherence,
    }, f_1q * f_2q * f_idle * f_transfer * f_coherence
