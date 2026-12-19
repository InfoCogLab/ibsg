"""Minimal module for loading / constructing meaning space and prior. """
import pandas as pd
from dataclasses import dataclass
from typing import Any

# These aren't really necessary...
@dataclass
class Referent:
    def __init__(self, name: Any, properties: dict[str, Any] = {}, **kwargs) -> None:
        """Initialize a referent.

        Args:
            name: an ID representing the name of the referent
        """
        self.name = name
        self.__dict__.update(properties, **kwargs)


@dataclass(frozen=True)
class Universe:
    """The universe is the collection of possible referent objects for a meaning."""

    referents: tuple[Referent, ...]
    prior: tuple[float, ...]

    def __init__(self, referents, prior=None):
        # use of __setattr__ is to work around the issues with @dataclass(frozen=True)
        object.__setattr__(self, "referents", referents)
        # When only referents are passed in, make the priors a unifrom distribution


        if prior is None:
            # Make a tuple for the uniform prior
            prior = tuple(1 / len(referents) for _ in referents)

        # Otherwise: do NOT convert prior, preserve arrays, lists, tuples, etc.
        object.__setattr__(self, "prior", prior)



    def _referents_by_name(self):
        return {referent.name: referent for referent in self.referents}

    def size(self):
        return len(self.referents)

    def __len__(self):
        return self.size()



def load_universe(
    universe_fn: str,
    prior_fn: str,
) -> Universe:
    """Construct a universe from csv files."""
    return build_universe(
        pd.read_csv(universe_fn),
        pd.read_csv(prior_fn)
        if prior_fn is isinstance(prior_fn, str)
        else None,  # ignore if not a filename (e.g. a temp param)
    )


def build_universe(
    referents_df: pd.DataFrame,
    prior_df: pd.DataFrame = None,
    features: list[str] = None,
) -> Universe:
    """Construct a universe from dataframes encoding referents and a prior over them.

    Args:
        referents_df: DataFrame of referents

        prior_df: DataFrame encoding prior / communicative need distribution over referents

        features: list of column-names of `referents_df` to encode as a feature vector (stored in a tuple named `point`) associated with each referent. For example, if ['x', 'y', 'z'] is passed, then a possible value of referent.point could be (0.2, -8, 10). Default is None, and all columns of `referents_df` except 'name' will be considered features.
    """
    assert (referents_df["name"] == prior_df["name"]).all()

    referents_df = referents_df.loc[
        :, ~referents_df.columns.str.contains("^Unnamed")
    ]  # if we forgot index=False

    if features is None:
        features = [feature for feature in referents_df.columns if feature != "name"]
        if not features:
            features = None

    referents = tuple(
        Referent(
            record["name"],
            properties={
                "point": tuple(record[f] for f in features)
                if features is not None
                else record["name"]
            },
        )
        for record in referents_df.to_dict("records")
    )
    prior = prior_df["probability"].values

    return Universe(referents, prior)
