"""Matrix optimizer defaults shared by the CLI and model construction."""

MATRIX_OPTIMIZER_DEFAULTS = {
    "muon": dict(matrix_lr=0.02, precond_freq=None, precond_solver=None),
    "soap": dict(matrix_lr=0.003, precond_freq=10, precond_solver="pogo"),
    "splus": dict(matrix_lr=0.1, precond_freq=100, precond_solver="eigh"),
}


def resolve_matrix_options(matrix_optimizer, use_diloco, matrix_lr=None, precond_freq=None,
                           precond_solver=None, precond_max_dim=4096):
    """Resolve defaults before batch scaling, logging, and optimizer construction."""
    if matrix_optimizer not in MATRIX_OPTIMIZER_DEFAULTS:
        raise ValueError(f"Unknown matrix optimizer: {matrix_optimizer}")
    if matrix_optimizer != "muon" and not use_diloco:
        raise ValueError(f"--matrix-optimizer={matrix_optimizer} requires --use-diloco=1")
    if precond_freq is not None and precond_freq <= 0:
        raise ValueError("--precond-freq must be positive")
    if precond_max_dim <= 0:
        raise ValueError("--precond-max-dim must be positive")
    if precond_solver is not None and precond_solver not in ("pogo", "eigh", "subspace"):
        raise ValueError(f"Unknown preconditioner solver: {precond_solver}")
    defaults = MATRIX_OPTIMIZER_DEFAULTS[matrix_optimizer]
    return (
        defaults["matrix_lr"] if matrix_lr is None else matrix_lr,
        defaults["precond_freq"] if precond_freq is None else precond_freq,
        defaults["precond_solver"] if precond_solver is None else precond_solver,
    )
