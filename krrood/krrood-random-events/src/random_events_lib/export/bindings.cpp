#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "interval.h"
#include "product_algebra.h"
#include "set.h"

namespace py = pybind11;

/**
 * @param simple_sets Simple sets given from Python.
 * @return The simple sets, each of the kind a composite set of SimpleSetT holds.
 * @throws std::invalid_argument If a simple set is of another kind.
 */
template<typename SimpleSetT>
SimpleSetSetPtr_t simple_sets_of_kind(const SimpleSetSet_t &simple_sets) {
    for (auto const &simple_set: simple_sets) {
        if (!std::dynamic_pointer_cast<SimpleSetT>(simple_set)) {
            throw std::invalid_argument(
                std::string("a composite set of ") + typeid(SimpleSetT).name() + " cannot hold a " +
                typeid(*simple_set).name());
        }
    }
    return make_shared_simple_set_set(simple_sets);
}

PYBIND11_MODULE(random_events_lib, handle) {
    handle.doc()= "A module for handling random events";

    // Simple sets are values: Python reads them but never changes them, since composite sets share them.
    py::class_<AbstractSimpleSet, std::shared_ptr<AbstractSimpleSet>>(handle, "AbstractSimpleSet")
        .def("intersection_with", &AbstractSimpleSet::intersection_with)
        // a list keeps the order of the simple sets, which a Python set would lose
        .def("complement", [](AbstractSimpleSet &x){
            auto const complement = x.complement();
            return std::vector<AbstractSimpleSetPtr_t>(complement->begin(), complement->end());
        })
        .def("is_empty", &AbstractSimpleSet::is_empty)
        .def("difference_with", [](AbstractSimpleSet &x, AbstractSimpleSet &y) {
            auto const difference = x.difference_with(y.share_more());
            return std::vector<AbstractSimpleSetPtr_t>(difference->begin(), difference->end());
        })
        .def("__repr__", &AbstractSimpleSet::to_string)
        .def("__eq__", &AbstractSimpleSet::operator==)
        .def("__lt__", &AbstractSimpleSet::operator<)
        .def("__hash__", &AbstractSimpleSet::hash);


    py::class_<AbstractCompositeSet, std::shared_ptr<AbstractCompositeSet>>(handle, "AbstractCompositeSet")
        .def_property_readonly("simple_sets",
            // a list keeps the order of the simple sets, which a Python set would lose
            [](const AbstractCompositeSet &x){
                return std::vector<AbstractSimpleSetPtr_t>(x.simple_sets->begin(), x.simple_sets->end());
            })
        .def("is_empty", &AbstractCompositeSet::is_empty)
        .def("is_disjoint", &AbstractCompositeSet::is_disjoint)
        .def("simplify", &AbstractCompositeSet::simplify)
        .def("make_disjoint", &AbstractCompositeSet::make_disjoint)
        .def("intersection_with", pybind11::overload_cast<const AbstractCompositeSetPtr_t&>(&AbstractCompositeSet::intersection_with), "Intersect this with another composite set.")
        .def("intersection_with_simple_set", pybind11::overload_cast<const AbstractSimpleSetPtr_t&>(&AbstractCompositeSet::intersection_with), "Intersect this with another simple set.")
        .def("complement", [](const AbstractCompositeSet &x){return x.complement();})
        .def("union_with", pybind11::overload_cast<const AbstractCompositeSetPtr_t&>(&AbstractCompositeSet::union_with), "Union this with another composite set.")
        .def("union_with", pybind11::overload_cast<const AbstractSimpleSetPtr_t&>(&AbstractCompositeSet::union_with), "Union this with a simple set.")
        .def("difference_with", pybind11::overload_cast<const AbstractCompositeSetPtr_t&>(&AbstractCompositeSet::difference_with), "Difference this with another composite set.")
        .def("difference_with", pybind11::overload_cast<const AbstractSimpleSetPtr_t&>(&AbstractCompositeSet::difference_with), "Difference this with a simple set.")
        .def("subtract_disjoint", &AbstractCompositeSet::subtract_disjoint,
             "Subtract a composite set from this via incremental bounded subtraction. "
             "Precondition: this composite set must already be a disjoint union. "
             "Equivalent to (this & ~other) but stays bounded inside the same space as this composite set, "
             "avoids complement() across the full ambient space, and never calls make_disjoint().")
        .def("add_new_simple_set", &AbstractCompositeSet::add_new_simple_set)
        .def("__repr__", &AbstractCompositeSet::to_string)
        .def("__eq__", &AbstractCompositeSet::operator==)
        .def("__lt__", &AbstractCompositeSet::operator<)
        .def("__hash__", &AbstractCompositeSet::hash);


    py::enum_<BorderType>(handle, "BorderType")
        .value("OPEN", BorderType::OPEN)
        .value("CLOSED", BorderType::CLOSED);


    py::class_<SimpleInterval, AbstractSimpleSet, std::shared_ptr<SimpleInterval>>(handle, "SimpleInterval")
        .def(py::init([](const double lower, const double upper, const BorderType left, const BorderType right) {
            return SimpleInterval::make_shared(lower, upper, left, right);
        }))
        .def_readonly("lower", &SimpleInterval::lower)
        .def_readonly("upper", &SimpleInterval::upper)
        .def_readonly("left", &SimpleInterval::left)
        .def_readonly("right", &SimpleInterval::right);


    py::class_<Interval, AbstractCompositeSet, std::shared_ptr<Interval>>(handle, "Interval")
        .def(py::init())
        .def(py::init([](SimpleInterval const &x) {
            return Interval::make_shared(SimpleInterval::make_shared(x));
        }))
        .def(py::init([](SimpleSetSet_t const &x) {
            return Interval::make_shared(simple_sets_of_kind<SimpleInterval>(x));
        }));


    handle.def("closed", &closed, "Create a closed interval");
    handle.def("open", py::overload_cast<const double, const double>(&open), "Create an open interval");
    handle.def("closed_open", &closed_open, "Create a closed-open interval");
    handle.def("open_closed", &open_closed, "Create an open-closed interval");
    handle.def("singleton", &singleton, "Create a singleton interval");
    handle.def("empty", &empty, "Create an empty interval");
    handle.def("reals", &reals, "Create the real line interval");


    py::class_<SetElement, AbstractSimpleSet, std::shared_ptr<SetElement>>(handle, "SetElement")
        .def(py::init([](const std::size_t number_of_all_elements) {
            return make_shared_set_element(number_of_all_elements);
        }))
        .def(py::init([](const int element_index, const std::size_t number_of_all_elements) {
            return make_shared_set_element(element_index, number_of_all_elements);
        }))
        .def_readonly("element_index", &SetElement::element_index)
        .def_readonly("number_of_all_elements", &SetElement::number_of_all_elements);


    py::class_<Set, AbstractCompositeSet, std::shared_ptr<Set>>(handle, "Set")
        .def(py::init([](const std::size_t number_of_all_elements) {
            return make_shared_set(number_of_all_elements);
        }))
        .def(py::init([](SimpleSetSet_t const &x, const std::size_t number_of_all_elements) {
            return make_shared_set(simple_sets_of_kind<SetElement>(x), number_of_all_elements);
        }))
        .def(py::init([](SetElement const &x, const std::size_t number_of_all_elements) {
            return make_shared_set(make_shared_set_element(x), number_of_all_elements);
        }))
        .def_readonly("number_of_all_elements", &Set::number_of_all_elements);

    py::class_<SimpleEvent, AbstractSimpleSet, std::shared_ptr<SimpleEvent>>(handle, "SimpleEvent")
        .def(py::init())
        .def(py::init([](VariableMap const &x) {
            auto p = std::make_shared<VariableMap>(x);
            return std::make_shared<SimpleEvent>(p);
        }))
        .def(py::init([](VariableSet const &x) {
            auto const p = make_shared_variable_set(x);
            return std::make_shared<SimpleEvent>(p);
        }))
        .def_property("variable_map", [](SimpleEvent const &x){return * x.variable_map;},
            [](SimpleEvent &x, VariableMap const &v){x.variable_map = std::make_shared<VariableMap>(v);})
        .def("marginal", [](const SimpleEvent &x, VariableSet const &y) {
            auto const p = make_shared_variable_set(y);
            return x.marginal(p);
        })
        .def("fill_missing_variables", [](const SimpleEvent &e, const VariableSet &v) {
            auto const p = make_shared_variable_set(v);
            e.fill_missing_variables(p);});

    py::class_<Event, AbstractCompositeSet, std::shared_ptr<Event>>(handle, "Event")
        .def(py::init())
        .def(py::init([](SimpleSetSet_t const &x) {
            return make_shared_event(simple_sets_of_kind<SimpleEvent>(x));
        }))
        .def(py::init([](SimpleEvent const &x) {
            auto p = std::make_shared<SimpleEvent>(x);
            return make_shared_event(p);
        }))
        .def("simplify_once", &Event::simplify_once)
        .def("fill_missing_variables", [](const Event &e, const VariableSet &v) {
            auto const p = make_shared_variable_set(v);
            e.fill_missing_variables(p);
        })
        .def("marginal", [](const Event &x, VariableSet const &y) {
            auto const p = make_shared_variable_set(y);
            return x.marginal(p);
        });


    py::class_<AbstractVariable, std::shared_ptr<AbstractVariable>>(handle, "AbstractVariable")
        .def("__eq__", &AbstractVariable::operator==)
        .def("__lt__", &AbstractVariable::operator<)
        .def("__hash__", [](AbstractVariable const &x) {
            return std::hash<std::string>{}(*x.name);
        });

    py::class_<Symbolic, AbstractVariable, std::shared_ptr<Symbolic>>(handle, "Symbolic")
        .def(py::init([](std::string const &x, Set const &y) {
            auto const p = std::make_shared<std::string>(x);
            auto const q = std::make_shared<Set>(y);
            return std::make_shared<Symbolic>(p, q);
        }))
        .def_property("name", [](Symbolic const &x){return *x.name;},
            [](Symbolic &x, std::string const &v){x.name = std::make_shared<std::string>(v);})
        .def_property("domain", [](Symbolic const &x){return *x.domain;},
            [](Symbolic &x, Set const &v){x.domain = std::make_shared<Set>(v);});


    py::class_<Continuous, AbstractVariable, std::shared_ptr<Continuous>>(handle, "Continuous")
        .def(py::init([](std::string const &x) {
            auto const p = std::make_shared<std::string>(x);
            return std::make_shared<Continuous>(p);
        }))
        .def_property("name", [](Continuous const &x){return *x.name;},
            [](Continuous &x, std::string const &v){x.name = std::make_shared<std::string>(v);});


    py::class_<Integer, AbstractVariable, std::shared_ptr<Integer>>(handle, "Integer")
        .def(py::init([](std::string const &x) {
            auto const p = std::make_shared<std::string>(x);
            return std::make_shared<Integer>(p);
        }))
        .def_property("name", [](Integer const &x){return *x.name;},
            [](Integer &x, std::string const &v){x.name = std::make_shared<std::string>(v);});

}
