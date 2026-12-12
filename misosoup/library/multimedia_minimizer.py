"""Find minimal communities viable across multiple media."""

import logging
import math
from dataclasses import asdict, replace
from numbers import Real
from pathlib import Path
from typing import Mapping, Optional, Union

import yaml
from gurobipy import Constr, Env
from reframed.solvers.solution import Status
from reframed.solvers.solver import Parameter

from ..reframed.joint_solver import (
    FluxBounds,
    JointSolver,
    MultimediaResult,
    SolverCall,
)
from ..reframed.layered_community import LayeredCommunity

RawBound = Union[float, list[float], tuple[float, float]]
MediaInput = Union[str, Path, Mapping[str, Mapping[str, RawBound]]]


def _number(value: object, label: str) -> float:
    """Reject non-numeric values, booleans, and NaNs."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be numeric.")

    result = float(value)
    if math.isnan(result):
        raise ValueError(f"{label} must not be NaN.")

    return result


def _growth_threshold(value: object, label: str) -> float:
    """Validate a strictly positive finite growth requirement."""
    threshold = _number(value, label)
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"{label} must be positive and finite.")

    return threshold


def _bounds(value: object, default_upper: float, label: str) -> FluxBounds:
    """Normalize a scalar lower bound or an explicit lower/upper pair."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"{label} must contain exactly two bounds.")

        lower = _number(value[0], label)
        upper = _number(value[1], label)
    else:
        lower = _number(value, label)
        upper = default_upper

    if lower > upper or lower == math.inf or upper == -math.inf:
        raise ValueError(f"{label} has invalid lower/upper bounds.")

    return lower, upper


def _load_media(source: MediaInput) -> Mapping[str, object]:
    """Read one media mapping without reserving a base_medium entry."""
    data: object
    if isinstance(source, (str, Path)):
        with Path(source).open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
    else:
        data = source

    if not isinstance(data, Mapping) or not data:
        raise ValueError("Provide at least one named medium.")

    if any(not isinstance(key, str) or not key for key in data):
        raise ValueError("Medium IDs must be nonempty strings.")

    return data


class MultimediaMinimizer:
    """Coordinate joint minimal-community searches over named media."""

    def __init__(
        self,
        community: LayeredCommunity,
        media: MediaInput,
        minimal_growth: float = 0.01,
        growth_overrides: Optional[Mapping[str, Mapping[str, float]]] = None,
        env: Optional[Env] = None,
        params: Optional[Mapping[Parameter, float]] = None,
        cache_file: Optional[Union[str, Path]] = None,
    ) -> None:
        """Load conditions and construct an independent joint solver.

        Parameters
        ----------
        community : LayeredCommunity
            Existing network template, whose model and solver are not modified.
        media : str, Path, or Mapping
            YAML path or mapping of medium IDs to environmental exchange bounds.
            A scalar specifies a lower bound; a pair specifies both bounds.
            Omitted exchanges have uptake closed and retain their upper bounds.
        minimal_growth : float, optional
            Positive finite default for every organism's growth flux; default 0.01.
        growth_overrides : Mapping, optional
            Thresholds keyed by medium, then merged organism biomass reaction ID.
            Missing media or reaction entries use minimal_growth. Every selected
            organism must meet its threshold in every medium.
        env : Env, optional
            Gurobi environment for the new joint solver.
        params : Mapping, optional
            Solver parameters overriding the community's solver parameters.
        cache_file : str or Path, optional
            YAML file recording the search progress. Each community found is
            saved with its solver measurements but without fluxes. An existing
            file is restored when the search starts, so an interrupted search
            continues where it stopped. The file must describe the same
            optimization problem and solver tolerances.

        Raises
        ------
        ValueError
            If the community is empty, media or growth requirements are invalid,
            or a medium names an existing reaction outside the exchange map.

        Notes
        -----
        Unknown medium reactions are logged and ignored. Every YAML top-level
        key names an independent medium; base_medium has no special meaning.
        """
        self.community = community
        if not community.organisms:
            raise ValueError("The community must contain at least one organism.")

        self.minimal_growth = _growth_threshold(minimal_growth, "minimal_growth")
        self.media = self._normalize_media(_load_media(media))
        self.growth_thresholds = self._normalize_growth(growth_overrides or {})
        self.cache_file = None if cache_file is None else Path(cache_file)
        self.joint_solver = JointSolver(
            community, self.media, self.growth_thresholds, env=env, params=params  # type: ignore
        )

        # Taken before minimize adds exclusion constraints to the problem
        self._problem_hash = self.joint_solver.problem_hash()

    def _normalize_media(
        self, media: Mapping[str, object]
    ) -> dict[str, dict[str, FluxBounds]]:
        """Validate environmental keys and close uptake for omitted exchanges."""
        model = self.community.merged_model
        exchanges = set(self.community._ext_met_exchange_map.values())

        normalized: dict[str, dict[str, FluxBounds]] = {}
        for medium, composition in media.items():
            if not isinstance(composition, Mapping):
                raise ValueError(f"Medium {medium!r} must map reaction IDs to bounds.")

            bounds = {
                reaction: _bounds(0.0, float(model.reactions[reaction].ub), reaction)
                for reaction in self.community._ext_met_exchange_map.values()
            }

            for reaction, value in composition.items():
                if not isinstance(reaction, str):
                    raise ValueError(
                        f"Reaction IDs in medium {medium!r} must be strings."
                    )

                if reaction not in model.reactions:
                    logging.warning(
                        "Missing reaction %s in model %s for medium %s",
                        reaction,
                        model.id,
                        medium,
                    )
                    continue

                if reaction not in exchanges:
                    raise ValueError(
                        f"Reaction {reaction!r} in medium {medium!r} is not an environmental exchange."
                    )

                bounds[reaction] = _bounds(
                    value, float(model.reactions[reaction].ub), f"{medium}/{reaction}"
                )

            normalized[medium] = bounds

        return normalized

    def _growth_reactions(self) -> set[str]:
        """Identify organism growth through reaction maps."""
        reactions: set[str] = set()
        for organism, model in self.community.organisms.items():
            biomass = model.biomass_reaction
            if (
                biomass is None
                or (organism, biomass) not in self.community.reaction_map
            ):
                raise ValueError(
                    f"Organism {organism!r} has no mapped biomass reaction."
                )
            reactions.add(self.community.reaction_map[(organism, biomass)])

        return reactions

    def _normalize_growth(
        self, overrides: Mapping[str, Mapping[str, float]]
    ) -> dict[str, dict[str, float]]:
        """Resolve partial medium/reaction overrides against the common default."""
        unknown_media = set(overrides) - set(self.media)
        if unknown_media:
            raise ValueError(
                f"Unknown media in growth_overrides: {sorted(unknown_media)}"
            )

        growth_reactions = self._growth_reactions()
        normalized: dict[str, dict[str, float]] = {}

        # values not specified get mapped to the minimal_growth value, otherwise overrides are applied
        for medium in self.media:
            thresholds = dict.fromkeys(sorted(growth_reactions), self.minimal_growth)

            entries = overrides.get(medium, {})
            if not isinstance(entries, Mapping):
                raise ValueError(f"Growth overrides for {medium!r} must be a mapping.")

            for reaction, value in entries.items():
                if reaction not in growth_reactions:
                    raise ValueError(
                        f"{reaction!r} is not a merged organism growth reaction."
                    )
                thresholds[reaction] = _growth_threshold(value, f"{medium}/{reaction}")

            normalized[medium] = thresholds

        return normalized

    def minimize(self) -> tuple[list[MultimediaResult], MultimediaResult]:
        """
        Enumerate minimal communities subject to growth in every medium.

        Returns
        -------
        solutions : list of MultimediaResult
            Minimal species selections with per-medium fluxes. Search stops at
            the first non-optimal solve and returns the results found so far.
        final : MultimediaResult
            Result of the solve that stopped the search, excluded from solutions.
            Its solver call status INFEASIBLE indicates complete enumeration.
            Other statuses indicate that completeness was not established, and a
            SUBOPTIMAL incumbent keeps its community and fluxes for inspection.

        Raises
        ------
        RuntimeError
            If the minimizer's joint solver has already been closed, or if a
            cached community no longer satisfies the growth requirements.
        ValueError
            If the cache file describes different organisms, media, growth
            thresholds, or network stoichiometry and bounds.

        Notes
        -----
        With a cache file, the communities it records are restored first, in the
        order they were found. Their fluxes are recomputed with the selection
        fixed, so they are feasible but can differ from those of the interrupted
        search. The cache is kept after the search.
        """
        solutions: list[MultimediaResult] = []
        community_constraints: list[Constr] = []

        try:
            if self.cache_file is not None:
                solutions = self._restore_cache()

                # Cached communities are excluded only after their fluxes are known
                community_constraints.extend(
                    self.joint_solver.exclude_community(solution.community)
                    for solution in solutions
                )
                self._save_cache(solutions)

            while True:
                logging.info("Starting community search...")
                solution = self.joint_solver.solve()

                if solution.solver_call.status != Status.OPTIMAL:
                    logging.info(
                        "Solution status: %s", str(solution.solver_call.status)
                    )
                    break

                logging.info(
                    "Community size: %i, members: %s",
                    solution.solver_call.cardinality,
                    ", ".join(solution.community),
                )
                community_constraints.append(
                    self.joint_solver.exclude_community(solution.community)
                )
                solutions.append(solution)

                if self.cache_file is not None:
                    self._save_cache(solutions)

        finally:
            if community_constraints:
                self.joint_solver.problem.remove(community_constraints)
                self.joint_solver.problem.update()

        return solutions, solution

    def _cache_problem(self) -> dict[str, object]:
        """Describe the search so that a cache from another problem is rejected."""
        return {
            "organisms": list(self.community.organisms),
            "media": {
                medium: {reaction: list(bounds) for reaction, bounds in entries.items()}
                for medium, entries in self.media.items()
            },
            "growth_thresholds": self.growth_thresholds,
            "problem_hash": self._problem_hash,
        }

    def _restore_cache(self) -> list[MultimediaResult]:
        """Recompute the fluxes of every community recorded in the cache file."""
        assert self.cache_file is not None
        if not self.cache_file.exists():
            return []

        cache = yaml.safe_load(self.cache_file.read_text(encoding="utf-8"))
        if cache["problem"] != self._cache_problem():
            raise ValueError(
                f"The cache file {self.cache_file} describes a different problem."
            )

        entries = cache["communities"]
        logging.info(
            "Restoring %i communities from cache file: %s",
            len(entries),
            self.cache_file,
        )

        restored: list[MultimediaResult] = []
        for step, entry in enumerate(entries, start=1):
            community = tuple(entry["community"])
            logging.info(
                "Recomputing fluxes of cached community %i/%i: %s",
                step,
                len(entries),
                ", ".join(community),
            )
            result = self.joint_solver.solve_selection(community)

            status = result.solver_call.status
            if status != Status.OPTIMAL:
                raise RuntimeError(
                    f"Cached community {community} is {status.name} in this problem."
                )

            recorded = entry["solver_call"]
            solver_call = SolverCall(
                **{**recorded, "status": Status[recorded["status"]]}
            )
            restored.append(replace(result, solver_call=solver_call))

        logging.info("Cache restored, continuing community search...")
        return restored

    def _save_cache(self, solutions: list[MultimediaResult]) -> None:
        """Record the communities found so far, without their fluxes."""
        assert self.cache_file is not None
        cache = {
            "problem": self._cache_problem(),
            "communities": [
                {
                    "community": list(solution.community),
                    "solver_call": {
                        **asdict(solution.solver_call),
                        "status": solution.solver_call.status.name,
                    },
                }
                for solution in solutions
            ],
        }

        # Replacing a complete temporary file keeps an interruption
        # from leaving a truncated cache
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_file.with_name(f"{self.cache_file.name}.tmp")
        temporary.write_text(yaml.safe_dump(cache, sort_keys=False), encoding="utf-8")
        temporary.replace(self.cache_file)

    def close(self) -> None:
        """Release the joint solver without closing the supplied community."""
        self.joint_solver.close()
