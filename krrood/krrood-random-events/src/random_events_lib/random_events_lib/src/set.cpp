#include "set.h"
#include <functional>
#include <stdexcept>
#include <vector>

// SetElement

SetElement::SetElement(const std::size_t number_of_all_elements_) {
    this->number_of_all_elements = number_of_all_elements_;
    this->element_index = -1;
}

SetElement::SetElement(const int element_index, const std::size_t number_of_all_elements_) {
    this->number_of_all_elements = number_of_all_elements_;
    this->element_index = element_index;
    if (element_index < 0) {
        throw std::invalid_argument("element_index must be non-negative");
    }
    if (static_cast<std::size_t>(element_index) >= number_of_all_elements) {
        throw std::invalid_argument("element_index must be less than the number of all elements");
    }
}

AbstractSimpleSetPtr_t SetElement::intersection_with(const AbstractSimpleSetPtr_t &other) {
    const auto &derived_other = same_kind<SetElement>(*other);
    auto result = make_shared_set_element(number_of_all_elements);
    if (this->element_index == derived_other.element_index) {
        result->element_index = this->element_index;
    }
    return result;
}

SimpleSetSetPtr_t SetElement::complement() {
    std::vector<AbstractSimpleSetPtr_t> other_elements;
    other_elements.reserve(number_of_all_elements);
    for (std::size_t index = 0; index < number_of_all_elements; ++index) {
        if (static_cast<int>(index) == element_index) {
            continue;
        }
        other_elements.push_back(make_shared_set_element(static_cast<int>(index), number_of_all_elements));
    }
    auto result = make_shared_simple_set_set();
    result->insert(other_elements.begin(), other_elements.end());
    return result;
}

bool SetElement::is_empty() {
    return this->element_index < 0;
}

std::size_t SetElement::hash() const {
    return std::hash<int>{}(element_index);
}

bool SetElement::operator==(const AbstractSimpleSet &other) {
    const auto &derived_other = same_kind<SetElement>(other);
    return number_of_all_elements == derived_other.number_of_all_elements &&
           element_index == derived_other.element_index;
}

bool SetElement::operator<(const AbstractSimpleSet &other) {
    const auto &derived_other = same_kind<SetElement>(other);
    if (number_of_all_elements != derived_other.number_of_all_elements) {
        return number_of_all_elements < derived_other.number_of_all_elements;
    }
    return element_index < derived_other.element_index;
}

std::string SetElement::non_empty_to_string() {
    return std::to_string(element_index);
}

// Set

Set::Set(const SetElementPtr_t &element_, const std::size_t number_of_all_elements_) {
    this->simple_sets = make_shared_simple_set_set();
    this->simple_sets->insert(element_);
    this->number_of_all_elements = number_of_all_elements_;
}

Set::Set(const std::size_t number_of_all_elements_) {
    this->simple_sets = make_shared_simple_set_set();
    this->number_of_all_elements = number_of_all_elements_;
}

Set::Set(const SimpleSetSetPtr_t &elements_, const std::size_t number_of_all_elements_) {
    this->number_of_all_elements = number_of_all_elements_;
    this->simple_sets = make_shared_simple_set_set(elements_->begin(), elements_->end());
}

AbstractCompositeSetPtr_t Set::make_new_empty() const {
    return std::make_shared<Set>(number_of_all_elements);
}

AbstractCompositeSetPtr_t Set::simplify() {
    // The simple sets are kept ordered and unique, so the set is already as short as it can be.
    return std::make_shared<Set>(simple_sets, number_of_all_elements);
}

std::string Set::to_string() {
    if (is_empty()) {
        return EMPTY_SET_SYMBOL;
    }
    std::string result = "{";
    bool first = true;
    for (auto const &simple_set: *simple_sets) {
        if (!first) {
            result.append(", ");
        }
        first = false;
        result.append(simple_set->to_string());
    }
    result.push_back('}');
    return result;
}
