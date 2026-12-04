"""
The state of the degrees of freedom of a world, and trajectories of such states over
time.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing_extensions import MutableMapping, Self, TYPE_CHECKING, Iterator, Sequence
from uuid import UUID


import numpy as np

from krrood.symbolic_math.symbolic_math import FloatVariable
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.callbacks.callback import StateChangeCallback
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import (
    DofNotInWorldStateError,
    IncorrectWorldStateValueShapeError,
    MismatchingCommandLengthError,
    WrongWorldModelVersion,
    NonMonotonicTimeError,
)
from semantic_digital_twin.world_description.derivatives import Derivatives

if TYPE_CHECKING:
    from semantic_digital_twin.world import World


@dataclass(kw_only=True)
class WorldStateEntryView:
    """
    Returned if you access members in WorldState.

    Provides a more convenient interface to the data of a single DOF.
    """

    data: np.ndarray
    """
    The data for a single DOF, as a view into the WorldState's data array.
    """

    lock: threading.RLock
    """
    Lock for thread safety.

    This should be the same lock instance as the world has.
    """

    def __getitem__(self, item: Derivatives) -> float:
        with self.lock:
            return self.data[item]

    def __setitem__(self, key: Derivatives, value: float) -> None:
        with self.lock:
            self.data[key] = value

    @property
    def position(self) -> float:
        return self[Derivatives.position]

    @position.setter
    def position(self, value: float):
        self[Derivatives.position] = value

    @property
    def velocity(self) -> float:
        return self[Derivatives.velocity]

    @velocity.setter
    def velocity(self, value: float):
        self[Derivatives.velocity] = value

    @property
    def acceleration(self) -> float:
        return self[Derivatives.acceleration]

    @acceleration.setter
    def acceleration(self, value: float):
        self[Derivatives.acceleration] = value

    @property
    def jerk(self) -> float:
        return self[Derivatives.jerk]

    @jerk.setter
    def jerk(self, value: float):
        self[Derivatives.jerk] = value


@dataclass(kw_only=True)
class WorldState(MutableMapping[UUID, WorldStateEntryView]):
    """
    Tracks the state of all DOF in the world.

    Data is stored in a 4xN numpy array, such that it can be used as input for compiled
    functions without copying.

    This class adds a few convenience methods for manipulating this data.
    """

    _world: World = field(default=None)

    # 4 rows (pos, vel, acc, jerk), columns are joints
    _data: np.ndarray = field(default_factory=lambda: np.zeros((4, 0), dtype=float))

    # list of dof ids in column order
    _ids: list[UUID] = field(default_factory=list)

    # maps dof ids -> column index
    _index: dict[UUID, int] = field(default_factory=dict)

    version: int = 0
    """
    The version of the state.

    This increases whenever a change to the state of the kinematic model is made. Mostly
    triggered by updating connection values.
    """

    state_change_callbacks: list[StateChangeCallback] = field(
        default_factory=list, repr=False
    )
    """
    Callbacks to be called when the state of the world changes.
    """

    def _notify_state_change(self, **kwargs) -> None:
        """
        If you have changed the state of the world, call this function to trigger
        necessary events and increase the state version.
        """
        self.version += 1
        for callback in list(self.state_change_callbacks):
            callback.notify_state_change(**kwargs)

    def clear(self):
        with self.world_lock:
            self._data = np.zeros((4, 0), dtype=float)
            self._ids = []
            self._index = {}
            self.version += 1

    def _add_dof(self, *, uuid: UUID) -> None:
        """
        Append a degree of freedom with every derivative at zero.
        """
        with self.world_lock:
            idx = len(self._ids)
            self._ids.append(uuid)
            self._index[uuid] = idx
            # append a zero column
            new_col = np.zeros((4, 1), dtype=float)
            if self._data.shape[1] == 0:
                self._data = new_col
            else:
                self._data = np.hstack((self._data, new_col))

    def __getitem__(self, dof_id: UUID) -> WorldStateEntryView:
        with self.world_lock:
            if dof_id not in self._index:
                raise DofNotInWorldStateError(dof_id=dof_id)
            idx = self._index[dof_id]
            return WorldStateEntryView(
                data=self._data[:, idx], lock=self._world._world_lock
            )

    def __setitem__(
        self, dof_id: UUID, value: np.ndarray | WorldStateEntryView
    ) -> None:
        with self.world_lock:
            if dof_id not in self._index:
                raise DofNotInWorldStateError(dof_id=dof_id)
            if isinstance(value, WorldStateEntryView):
                value = value.data
            arr = np.asarray(value, dtype=float)
            if arr.shape != (4,):
                raise IncorrectWorldStateValueShapeError(dof_id=dof_id)
            idx = self._index[dof_id]
            self._data[:, idx] = arr

    def __delitem__(self, dof_id: UUID) -> None:
        with self.world_lock:
            if dof_id not in self._index:
                raise DofNotInWorldStateError(dof_id=dof_id)
            idx = self._index.pop(dof_id)
            self._ids.pop(idx)
            # remove column from data
            self._data = np.delete(self._data, idx, axis=1)
            # rebuild indices
            for i, nm in enumerate(self._ids):
                self._index[nm] = i

    def __iter__(self) -> Iterator[UUID]:
        with self.world_lock:
            return iter(self._ids)

    def __len__(self) -> int:
        with self.world_lock:
            return len(self._ids)

    def __eq__(self, other: Self) -> bool:
        with self.world_lock:
            if self is other:
                return True

            if len(self) != len(other):
                return False

            if set(self._ids) != set(other._ids):
                return False

            # align the columns of `other` to this state's column order, so that
            # states with the same per-DOF values compare equal regardless of
            # the order in which the DOFs were added
            other_column_order = [other._index[dof_id] for dof_id in self._ids]
            return np.allclose(
                self._data,
                other._data[:, other_column_order],
                rtol=1e-8,
                atol=1e-12,
                equal_nan=True,
            )

    def keys(self) -> list[UUID]:
        with self.world_lock:
            # return a copy so that callers cannot corrupt the internal bookkeeping
            return list(self._ids)

    def items(self) -> list[tuple[UUID, np.ndarray]]:
        with self.world_lock:
            return [
                (dof_id, self._data[:, self._index[dof_id]].copy())
                for dof_id in self._ids
            ]

    def values(self) -> list[np.ndarray]:
        with self.world_lock:
            return [self._data[:, self._index[dof_id]].copy() for dof_id in self._ids]

    def __contains__(self, dof_or_uuid: DegreeOfFreedom | UUID) -> bool:
        with self.world_lock:
            dof_id = (
                dof_or_uuid.id
                if isinstance(dof_or_uuid, DegreeOfFreedom)
                else dof_or_uuid
            )
            return dof_id in self._index

    def __repr__(self) -> str:
        with self.world_lock:
            return (
                f"{self.__class__.__name__}({{ "
                + ", ".join(
                    f"{n}: {list(self._data[:, i])}" for i, n in enumerate(self._ids)
                )
                + " })"
            )

    def to_uuid_position_dict(self) -> dict[uuid.UUID, float]:
        """
        :returns: A dictionary mapping each degree of freedom id to its current position.
        """
        return {dof_id: self[dof_id].position for dof_id in self._ids}

    def to_position_dict(self) -> dict[PrefixedName, float]:
        """
        :return: The position of every degree of freedom, by its name.
        """
        with self.world_lock:
            return {
                self._world.get_degree_of_freedom_by_id(entity_id=dof_id).name: self[
                    dof_id
                ].position
                for dof_id in self._ids
            }

    @property
    def world_lock(self) -> threading.RLock:
        return self._world._world_lock

    @property
    def data(self) -> list[float]:
        """
        :return: The derivatives of all degrees of freedom as one flat list, one
            derivative after the other.
        """
        return self._data.ravel().tolist()

    @property
    def ids(self) -> list[UUID]:
        """
        :return: The ids of the degrees of freedom, in column order.
        """
        return self._ids

    @property
    def positions(self) -> np.ndarray:
        """
        The position of every degree of freedom, in the order of this state.
        """
        return self.get_derivative(derivative=Derivatives.position)

    @property
    def velocities(self) -> np.ndarray:
        """
        The velocity of every degree of freedom, in the order of this state.
        """
        return self.get_derivative(derivative=Derivatives.velocity)

    @property
    def accelerations(self) -> np.ndarray:
        """
        The acceleration of every degree of freedom, in the order of this state.
        """
        return self.get_derivative(derivative=Derivatives.acceleration)

    @property
    def jerks(self) -> np.ndarray:
        """
        The jerk of every degree of freedom, in the order of this state.
        """
        return self.get_derivative(derivative=Derivatives.jerk)

    def column_indices(self, *, dofs: list[DegreeOfFreedom]) -> list[int]:
        """
        Retrieve the columns of the given degrees of freedom in the state data.

        Lets callers that repeatedly read the same degrees of freedom fetch a whole
        derivative row and index into it, instead of looking every dof up by id.

        ..note:: The columns are only valid until a degree of freedom is added to or
            removed from the state, which re-lays-out the data.
        :raises DofNotInWorldStateError: If a degree of freedom is not part of the state.
        """
        with self.world_lock:
            for dof in dofs:
                if dof.id not in self._index:
                    raise DofNotInWorldStateError(dof_id=dof.id)
            return [self._index[dof.id] for dof in dofs]

    def get_derivative(self, *, derivative: Derivatives) -> np.ndarray:
        """
        Retrieve the data for a whole derivative row.
        """
        with self.world_lock:
            return self._data[derivative, :]

    def set_derivative(self, *, derivative: Derivatives, new_state: np.ndarray) -> None:
        """
        Overwrite the data for a whole derivative row.

        Assums that the order of the DOFs is consistent.
        """
        with self.world_lock:
            self._data[derivative, :] = new_state

    def __deepcopy__(self, memo):
        """
        Create a deep copy of the WorldState.
        """
        with self.world_lock:
            new_state = WorldState(_world=self._world)
            new_state._data = self._data.copy()
            new_state._ids = self._ids.copy()
            new_state._index = self._index.copy()
            return new_state

    def add_degree_of_freedom(self, *, dof: DegreeOfFreedom) -> None:
        """
        Adds a degree of freedom to the world state, initializing its position to 0 or
        the nearest limit.
        """
        with self.world_lock:
            dof.create_variables()

            lower = dof.limits.lower.position
            upper = dof.limits.upper.position
            initial_position = 0

            if lower is not None:
                initial_position = max(lower, initial_position)
            if upper is not None:
                initial_position = min(upper, initial_position)

            self._add_dof(uuid=dof.id)
            self[dof.id].position = initial_position

    def get_variables(self) -> list[FloatVariable]:
        """
        Constructs and returns a list of variables representing the state of the system.

        The state is defined in terms of positions, velocities, accelerations, and jerks
        for each degree of freedom specified in the current state.

        :raises KeyError: If a degree of freedom defined in the state does not exist in
            the `degrees_of_freedom`.
        :returns: A combined list of variables corresponding to the positions,
            velocities, accelerations, and jerks for each degree of freedom in the
            state.
        """
        with self.world_lock:
            positions = [
                self._world.get_degree_of_freedom_by_id(
                    entity_id=v_id
                ).variables.position
                for v_id in self
            ]
            velocities = [
                self._world.get_degree_of_freedom_by_id(
                    entity_id=v_id
                ).variables.velocity
                for v_id in self
            ]
            accelerations = [
                self._world.get_degree_of_freedom_by_id(
                    entity_id=v_id
                ).variables.acceleration
                for v_id in self
            ]
            jerks = [
                self._world.get_degree_of_freedom_by_id(entity_id=v_id).variables.jerk
                for v_id in self
            ]
            return positions + velocities + accelerations + jerks

    @property
    def position_float_variables(self) -> list[FloatVariable]:
        return [v.variables.position for v in self._world.degrees_of_freedom]

    def _apply_control_commands(
        self,
        *,
        commands: np.ndarray,
        dt: float,
        derivative: Derivatives,
        measured_degrees_of_freedom: Sequence[DegreeOfFreedom],
    ) -> None:
        """
        Apply control commands to the specified derivative level, and integrate down to
        lower derivatives.

        :param commands: Control commands to be applied at the specified derivative
            level. The array length must match the number of free variables in the
            system.
        :param dt: Time step used for the integration of lower derivatives.
        :param derivative: The derivative level to which the control commands are
            applied.
        :param measured_degrees_of_freedom: The degrees of freedom whose position is
            measured rather than commanded, so it is not integrated.
        :raises MismatchingCommandLengthError: If there is not one command per degree of
            freedom.
        """
        with self.world_lock:
            if len(commands) != len(self._ids):
                raise MismatchingCommandLengthError(
                    expected_length=len(self._ids),
                    actual_length=len(commands),
                )
            measured_columns = self.column_indices(
                dofs=list(measured_degrees_of_freedom)
            )

            self.set_derivative(derivative=derivative, new_state=commands)

            for lower_derivative in range(derivative - 1, -1, -1):
                step = self.get_derivative(derivative=lower_derivative + 1) * dt
                if lower_derivative == Derivatives.position:
                    step[measured_columns] = 0.0
                self.set_derivative(
                    derivative=lower_derivative,
                    new_state=self.get_derivative(derivative=lower_derivative) + step,
                )

    def merge_state(self, *, other: WorldState) -> None:
        """
        Merges another WorldState into this one, overwriting values for any DOFs that
        are present in both states.

        If a DOF only exists in the other state, a DofNotInWorldStateError is raised.
        """
        for dof_id in other:
            if dof_id not in self:
                raise DofNotInWorldStateError(dof_id=dof_id)
            self_state_dof = self[dof_id]
            other_state_dof = other[dof_id]
            self_state_dof.position = other_state_dof.position
            self_state_dof.velocity = other_state_dof.velocity
            self_state_dof.acceleration = other_state_dof.acceleration
            self_state_dof.jerk = other_state_dof.jerk


@dataclass(kw_only=True)
class WorldStateView:
    """
    A lightweight view on a single time step of the trajectory that offers the same
    convenience interface as `WorldState` for per-DOF access.

    ..warning:: It does not own memory; mutation writes through to the parent trajectory.
    """

    _data: np.ndarray
    """
    Multidimensional array containing the recorded world state data.

    shape (4, N), view into trajectory.
    """

    _ids: list[UUID]
    """
    List of DOF ids in column order.
    """

    _index: dict[UUID, int]
    """
    Maps DOF ids to column indices.
    """

    lock: threading.RLock

    def __getitem__(self, dof_id: UUID) -> WorldStateEntryView:
        return WorldStateEntryView(
            data=self._data[:, self._index[dof_id]], lock=self.lock
        )

    @property
    def data(self) -> np.ndarray:
        return self._data

    @property
    def positions(self) -> np.ndarray:
        with self.lock:
            return self._data[Derivatives.position, :]

    @property
    def velocities(self) -> np.ndarray:
        with self.lock:
            return self._data[Derivatives.velocity, :]

    @property
    def accelerations(self) -> np.ndarray:
        with self.lock:
            return self._data[Derivatives.acceleration, :]

    @property
    def jerks(self) -> np.ndarray:
        with self.lock:
            return self._data[Derivatives.jerk, :]


@dataclass(kw_only=True)
class WorldStateTrajectory:
    """
    Represents a trajectory of world states over time in a given world.

    This class is used to track and manage a sequence of world states at various
    timestamps. It provides functionality to append new states to the trajectory, and to
    retrieve states or their timing information.
    """

    world: World
    """
    The world instance associated with this trajectory.
    """

    _ids: list[UUID] = field(default_factory=list)
    """
    List of DOF ids in column order.
    """

    _index: dict[UUID, int] = field(default_factory=dict)
    """
    Maps DOF ids to column indices.
    """

    _times: list[float] = field(default_factory=list, repr=False)
    """
    List of timestamps corresponding to the recorded world states.
    """

    _data: list[np.ndarray] = field(default_factory=list, repr=False)
    """
    List containing the recorded world state data as numpy arrays.

    Each array has shape (4, N).
    """

    _times_cache: np.ndarray | None = field(default=None, init=False, repr=False)
    """
    Cache for the numpy array of timestamps.
    """

    _data_cache: np.ndarray | None = field(default=None, init=False, repr=False)
    """
    Cache for the numpy array of world state data.
    """

    _world_version: int = field(init=False)
    """
    The version of the world model at the time of trajectory creation.

    All states appended to this trajectory must have the same version as this value.
    """

    def __post_init__(self):
        self._world_version = self.world.get_world_model_manager().version

    @property
    def times(self) -> np.ndarray:
        """
        Array of timestamps corresponding to the recorded world states.
        """
        with self.world_lock():
            if self._times_cache is None:
                self._times_cache = np.array(self._times, dtype=float)
            return self._times_cache

    @property
    def data(self) -> np.ndarray:
        """
        Multidimensional array containing the recorded world state data.

        The first dimension indexes time steps. The second dimension indexes the
        derivatives. The third dimension indexes the DOFs.
        """
        with self.world_lock():
            if self._data_cache is None:
                if not self._data:
                    # return an empty array with the correct number of dimensions
                    return np.zeros((0, 4, len(self._ids)), dtype=float)
                self._data_cache = np.stack(self._data, axis=0)
            return self._data_cache

    @classmethod
    def from_world_state(cls, *, state: WorldState, time: float) -> Self:
        """
        Creates an instance of the class using the given world state and timestamp.

        :param state: The current state of the world. Represents the state as an object
            of type `WorldState`.
        :param time: The timestamp associated with the state. This represents the
            specific time as a floating-point value.
        :return: An instance of the class created using the provided world state and
            timestamp.
        """
        return cls(
            world=state._world,
            _ids=state._ids.copy(),
            _index=state._index.copy(),
            _times=[time],
            _data=[state._data.copy()],
        )

    def world_lock(self):
        return self.world._world_lock

    def append(self, *, state: WorldState, time: float) -> None:
        """
        Appends a new state and corresponding time to the internal data structure,
        ensuring that the time values are monotonically increasing and world model
        version consistency is maintained.

        :param state: The current state of the world to append.
        :param time: The time corresponding to the new state to append. Must be greater
            than the last time in the series.
        """
        with self.world_lock():
            current_world_model_version = state._world.get_world_model_manager().version
            if current_world_model_version != self._world_version:
                raise WrongWorldModelVersion(
                    expected_version=self._world_version,
                    actual_version=current_world_model_version,
                )
            if self._times and time <= self._times[-1]:
                raise NonMonotonicTimeError(
                    last_time=float(self._times[-1]), attempted_time=time
                )
            self._times.append(time)
            self._data.append(state._data.copy())
            self._times_cache = None
            self._data_cache = None

    def records_degrees_of_freedom_of(self, *, state: WorldState) -> bool:
        """
        :param state: The state to compare the recorded states with.
        :return: Whether `state` holds the degrees of freedom of the recorded states, in
            the same order.
        """
        with self.world_lock():
            return state.ids == self._ids

    def adopt_world_model_of(self, *, state: WorldState) -> None:
        """
        Take the current model of the world of `state` as the one every appended state
        must have.

        :param state: A state of the world model to record from now on.
        :raises WrongWorldModelVersion: If `state` does not hold the degrees of freedom
            of the recorded states, see :meth:`records_degrees_of_freedom_of`.
        """
        with self.world_lock():
            current_world_model_version = state._world.get_world_model_manager().version
            if not self.records_degrees_of_freedom_of(state=state):
                raise WrongWorldModelVersion(
                    expected_version=self._world_version,
                    actual_version=current_world_model_version,
                )
            self._world_version = current_world_model_version

    def keys(self) -> Iterator[float]:
        with self.world_lock():
            yield from self._times

    def values(self) -> Iterator[WorldStateView]:
        """
        Yields state views for every time step.

        This method iterates over the available time steps and generates a
        `WorldStateView` object for each one. The yielded views represent the state at
        that specific time step.

        :yield: An iterator of `WorldStateView` objects representing the data at each
            time step.
        """
        with self.world_lock():
            for idx in range(len(self._times)):
                yield WorldStateView(
                    _data=self._data[idx],
                    _ids=self._ids,
                    _index=self._index,
                    lock=self.world._world_lock,
                )

    def items(self) -> Iterator[tuple[float, WorldStateView]]:
        with self.world_lock():
            yield from zip(self.keys(), self.values())
