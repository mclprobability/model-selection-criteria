from pysr import PySRRegressor


def get_models():
    """Configure and return symbolic regression model"""
    pysr = PySRRegressor(
        populations=1,
        population_size=200,
        model_selection="best",
        niterations=300,
        binary_operators=["+", "*", "-", "/"],
        unary_operators=["log", "sin", "cos", "exp", "square", "sqrt"],
        tournament_selection_n=10,
        maxsize=200,
        use_frequency=False,
        warmup_maxsize_by=0,
        deterministic=True,
        parallelism='serial',
        random_state=0,
        procs=0,
        batch_size=64,
        temp_equation_file=True,
    )
    return {"PySR": pysr}
