import cProfile
import unittest
import time
import random
from unittest import skip
from krrood.random_events import random_events_lib as rl
from krrood.random_events.sigma_algebra import EMPTY_SET_SYMBOL


@skip
class BindingsTestCase(unittest.TestCase):
    def test_intervals_with_bindings_but_in_old_class(self):
        """
        Using bindings, but in the old structure.
        """
        from krrood.random_events.interval import SimpleInterval, Bound, Interval

        t1 = time.time()
        for i in range(100):
            b = []
            for a in range(50):
                b.append(
                    SimpleInterval.from_data(
                        lower=random.randint(0, 100),
                        upper=random.randint(0, 100),
                        left=Bound.OPEN,
                        right=Bound.CLOSED,
                    )
                )
            z = Interval.from_simple_sets(*b)
            z.make_disjoint()
        print(f"\nwhen using the bindings within the old classes: {time.time() - t1}\n")

    def test_with_bindings_but_call_bindings_directly(self):
        """
        Only using bindings.
        """
        from krrood.random_events.interval import Bound

        t1 = time.time()
        for i in range(100):
            b = set()
            for a in range(50):
                b.add(
                    rl.SimpleInterval(
                        random.randint(0, 100),
                        random.randint(0, 100),
                        rl.BorderType.OPEN,
                        rl.BorderType.CLOSED,
                    )
                )
            z = rl.Interval(b)
            z.make_disjoint()
        print(f"\nwhen calling the bindings directly: {time.time() - t1}\n")

    def test_intervals_old(self):
        """
        No bindings, only python.
        """
        from krrood.random_events.before_bindings.interval_old import (
            SimpleInterval,
            Bound,
            Interval,
        )

        t1 = time.time()
        for i in range(100):
            b = []
            for a in range(50):
                b.append(
                    SimpleInterval(
                        random.randint(0, 100),
                        random.randint(0, 100),
                        Bound.OPEN,
                        Bound.CLOSED,
                    )
                )
            z = Interval(*b)
            z.make_disjoint()
        print(f"\nwithout bindings: {time.time() - t1}\n")


if __name__ == "__main__":
    cProfile.run("unittest.main()", sort="cumtime")


# %% properties of the bound C++ objects


def test_setting_the_variable_map_of_a_simple_event_changes_it():
    variable = rl.Continuous("x")
    simple_event = rl.SimpleEvent()
    simple_event.variable_map = {variable: rl.closed(0.0, 1.0)}
    assert simple_event.variable_map == {variable: rl.closed(0.0, 1.0)}


def test_an_empty_simple_set_reads_as_the_empty_set_symbol_every_time():
    empty_element = rl.SetElement(3)
    assert [repr(empty_element) for _ in range(3)] == [EMPTY_SET_SYMBOL] * 3
