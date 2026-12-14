#pragma once

#include "sigma_algebra.h"
#include <cstddef>

// FORWARD DECLARATIONS
class SetElement;
class Set;


// TYPEDEFS
using SetElementPtr_t = std::shared_ptr<SetElement>;
using SetPtr_t = std::shared_ptr<Set>;


template<typename... Args>
SetElementPtr_t make_shared_set_element(Args &&... args) {
    return std::make_shared<SetElement>(std::forward<Args>(args)...);
}


template<typename... Args>
SetPtr_t make_shared_set(Args &&... args) {
    return std::make_shared<Set>(std::forward<Args>(args)...);
}


/**
 * One element of a finite collection of elements, identified by its position in that collection, or the empty set.
 */
class SetElement : public AbstractSimpleSet {
public:

    /**
     * The number of elements in the collection the element is one of.
     */
    std::size_t number_of_all_elements;

    /**
     * The position of the element in the collection, -1 for the empty set.
     */
    int element_index;

    /**
     * Construct the empty set element.
     *
     * @param number_of_all_elements_ The number of elements in the collection.
     */
    explicit SetElement(std::size_t number_of_all_elements_);

    /**
     * Construct the set element of one element.
     *
     * @param element_index The position of the element in the collection.
     * @param number_of_all_elements_ The number of elements in the collection.
     * @throws std::invalid_argument If the position is not one of the collection.
     */
    SetElement(int element_index, std::size_t number_of_all_elements_);

    ~SetElement() override = default;

    AbstractSimpleSetPtr_t intersection_with(const AbstractSimpleSetPtr_t &other) override;

    SimpleSetSetPtr_t complement() override;

    bool is_empty() override;

    std::size_t hash() const override;

    /**
     * Two set elements are equal if their positions are equal; the number of all elements is not considered.
     *
     * @param other The other simple set.
     * @return True if they are equal.
     */
    bool operator==(const AbstractSimpleSet &other) override;

    std::string non_empty_to_string() override;

    /**
     * Set elements are ordered by their position; the number of all elements is not considered.
     *
     * @param other The other simple set.
     * @return True if this comes before the other.
     */
    bool operator<(const AbstractSimpleSet &other) override;

};


/**
 * A union of elements of a finite collection.
 */
class Set : public AbstractCompositeSet {
public:

    /**
     * The number of elements in the collection the elements are taken from.
     */
    std::size_t number_of_all_elements;

    explicit Set(std::size_t number_of_all_elements_);
    Set(const SetElementPtr_t &element_, std::size_t number_of_all_elements_);
    Set(const SimpleSetSetPtr_t &elements, std::size_t number_of_all_elements_);

    ~Set() override = default;

    AbstractCompositeSetPtr_t simplify() override;

    AbstractCompositeSetPtr_t make_new_empty() const override;

    std::string to_string() override;

};
