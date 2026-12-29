"""
Small structural causal models with a known graph, sampled with a fixed seed, for the
structure learning tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# %% sampling


def noisy_copy(values: np.ndarray, flip_rate: float, random_state) -> np.ndarray:
    """
    :param values: Binary values.
    :param flip_rate: How often a value is flipped.
    :param random_state: Source of randomness.
    :return: The values with that share flipped.
    """
    return values ^ (random_state.random(len(values)) < flip_rate)


def season_fork(row_count: int = 5000, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of season → ice_cream_sales, season → drowning_incidents, all binary.
    """
    random_state = np.random.default_rng(seed)
    season = random_state.integers(0, 2, row_count)
    return pd.DataFrame(
        {
            "season": season,
            "ice_cream_sales": noisy_copy(season, 0.2, random_state),
            "drowning_incidents": noisy_copy(season, 0.2, random_state),
        }
    )


def collider(row_count: int = 5000, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of A → C ← B, all binary, C the noisy disjunction of A and B.
    """
    random_state = np.random.default_rng(seed)
    first = random_state.integers(0, 2, row_count)
    second = random_state.integers(0, 2, row_count)
    return pd.DataFrame(
        {
            "A": first,
            "B": second,
            "C": noisy_copy(first | second, 0.1, random_state),
        }
    )


def chain_with_a_copy(row_count: int = 5000, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of A → B, with D an exact copy of B.
    """
    random_state = np.random.default_rng(seed)
    first = random_state.integers(0, 2, row_count)
    second = noisy_copy(first, 0.2, random_state)
    return pd.DataFrame({"A": first, "B": second, "D": second.copy()})


def measured_confounder(row_count: int = 20000, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of V → X ← C → Y, X → Y, all binary: V and C fair coins, X the noisy
        disjunction of V and C, Y that of X and C.
    """
    random_state = np.random.default_rng(seed)
    instrument = random_state.integers(0, 2, row_count)
    confounder = random_state.integers(0, 2, row_count)
    cause = noisy_copy(instrument | confounder, 0.1, random_state)
    return pd.DataFrame(
        {
            "V": instrument,
            "C": confounder,
            "X": cause,
            "Y": noisy_copy(cause | confounder, 0.1, random_state),
        }
    )


def pure_hidden_confounding(row_count: int = 20000, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of W → X ← L → Y, all binary, without the hidden L: X does not cause
        Y.
    """
    random_state = np.random.default_rng(seed)
    hidden = random_state.integers(0, 2, row_count)
    other = random_state.integers(0, 2, row_count)
    return pd.DataFrame(
        {
            "W": other,
            "X": noisy_copy(hidden | other, 0.1, random_state),
            "Y": noisy_copy(hidden, 0.1, random_state),
        }
    )


def hidden_cause_and_effect_confounder(
    row_count: int = 20000, seed: int = 0
) -> pd.DataFrame:
    """
    :return: Rows of W → X → Y with X ← L → Y, all binary, without the hidden L.
    """
    random_state = np.random.default_rng(seed)
    hidden = random_state.integers(0, 2, row_count)
    other = random_state.integers(0, 2, row_count)
    cause = noisy_copy(hidden | other, 0.1, random_state)
    return pd.DataFrame(
        {
            "W": other,
            "X": cause,
            "Y": noisy_copy(cause | hidden, 0.1, random_state),
        }
    )


# %% continuous columns


def linear_gaussian_collider(row_count: int = 2000, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of A → C ← B, C the sum of A and B plus Gaussian noise.
    """
    random_state = np.random.default_rng(seed)
    first = random_state.standard_normal(row_count)
    second = random_state.standard_normal(row_count)
    return pd.DataFrame(
        {
            "A": first,
            "B": second,
            "C": first + second + 0.5 * random_state.standard_normal(row_count),
        }
    )


def linear_gaussian_fork(row_count: int = 2000, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of X ← S → Y, each child its parent, or its negation, plus noise.
    """
    random_state = np.random.default_rng(seed)
    source = random_state.standard_normal(row_count)
    return pd.DataFrame(
        {
            "S": source,
            "X": source + 0.5 * random_state.standard_normal(row_count),
            "Y": -source + 0.5 * random_state.standard_normal(row_count),
        }
    )


def nonlinear_collider(row_count: int = 300, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of A → C ← B, C the sum of a sine of A and a square of B plus noise.
    """
    random_state = np.random.default_rng(seed)
    first = random_state.uniform(-3, 3, row_count)
    second = random_state.uniform(-2, 2, row_count)
    return pd.DataFrame(
        {
            "A": first,
            "B": second,
            "C": np.sin(first)
            + second**2
            + 0.3 * random_state.standard_normal(row_count),
        }
    )


def linear_gaussian_network(row_count: int = 300, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of A → C ← B, C → D, B → E, each child linear in its parents plus
        Gaussian noise.
    """
    random_state = np.random.default_rng(seed)
    a, b = random_state.standard_normal((2, row_count))
    c = 0.8 * a - 0.6 * b + random_state.standard_normal(row_count)
    return pd.DataFrame(
        {
            "A": a,
            "B": b,
            "C": c,
            "D": 0.7 * c + random_state.standard_normal(row_count),
            "E": -0.9 * b + random_state.standard_normal(row_count),
        }
    )


# %% several regimes


def regime_chain(
    row_count: int = 10000,
    seed: int = 0,
    cause_probabilities: tuple[float, float, float] = (0.1, 0.5, 0.9),
) -> pd.DataFrame:
    """
    :param cause_probabilities: The probability that X turns on in each regime.
    :return: Rows of R → X → Y, all discrete: X turns on with a probability its regime
        R sets, and Y is a noisy copy of X, the same in every regime.
    """
    random_state = np.random.default_rng(seed)
    regime = random_state.integers(0, 3, row_count)
    cause = (
        random_state.random(row_count) < np.array(cause_probabilities)[regime]
    ).astype(int)
    return pd.DataFrame(
        {"R": regime, "X": cause, "Y": noisy_copy(cause, 0.2, random_state)}
    )


# %% linear non-Gaussian


def linear_uniform_chain(row_count: int = 2000, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of A → B → C, each linear in its parent with uniform noise.
    """
    random_state = np.random.default_rng(seed)
    a = random_state.uniform(-1, 1, row_count)
    b = 2 * a + random_state.uniform(-1, 1, row_count)
    c = -1.5 * b + random_state.uniform(-1, 1, row_count)
    return pd.DataFrame({"A": a, "B": b, "C": c})


def hidden_confounder_of_a_child(row_count: int = 1000, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of A → B, L → B, L → C without the column of L, each linear in its
        parents with the cube of Gaussian noise, the noise of Maeda and Shimizu's
        simulations.
    """
    random_state = np.random.default_rng(seed)

    def noise() -> np.ndarray:
        return random_state.normal(0.0, np.sqrt(0.5), row_count) ** 3

    a, hidden = noise(), noise()
    b = 0.8 * a + 0.8 * hidden + noise()
    c = -0.8 * hidden + noise()
    return pd.DataFrame({"A": a, "B": b, "C": c})


def linear_uniform_collider(row_count: int = 1000, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of A, B, C, D and E each causing F, each uniform and F their sum plus
        uniform noise, so that F looks Gaussian to a test of normality.
    """
    random_state = np.random.default_rng(seed)
    causes = {name: random_state.uniform(-1, 1, row_count) for name in "ABCDE"}
    child = sum(causes.values()) + random_state.uniform(-1, 1, row_count)
    return pd.DataFrame({**causes, "F": child})


# %% nonlinear additive


def nonlinear_hidden_confounder_of_a_child(
    row_count: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """
    :return: Rows of A → B, L → B, L → C without the column of L, each child a sum of
        one nonlinear function per parent plus Gaussian noise.
    """
    random_state = np.random.default_rng(seed)
    a = random_state.uniform(-2, 2, row_count)
    hidden = random_state.uniform(-2, 2, row_count)
    b = np.sin(2 * a) + hidden**2 + 0.3 * random_state.standard_normal(row_count)
    c = np.tanh(2 * hidden) + 0.3 * random_state.standard_normal(row_count)
    return pd.DataFrame({"A": a, "B": b, "C": c})


# %% deterministic relations


def linear_deterministic_collider(row_count: int = 2000, seed: int = 0) -> pd.DataFrame:
    """
    :return: Rows of A → C ← B, C → D, C the sum of A and B without noise and the
        others Gaussian.
    """
    random_state = np.random.default_rng(seed)
    a, b = random_state.standard_normal((2, row_count))
    c = a + b
    return pd.DataFrame(
        {"A": a, "B": b, "C": c, "D": 0.8 * c + random_state.standard_normal(row_count)}
    )
