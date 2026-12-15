#include "gtest/gtest.h"
#include "set.h"
#include <set>


TEST(CPPSetElement, Constructor) {
    std::size_t all_elements = 3;
    SetElement set_element(1, all_elements);
    EXPECT_EQ(set_element.element_index, 1);
    EXPECT_EQ(set_element.number_of_all_elements, all_elements);

    SetElement set_element2(2, all_elements);
    EXPECT_EQ(set_element2.element_index, 2);
    EXPECT_EQ(set_element2.number_of_all_elements, all_elements);

    SetElement set_element3(all_elements);
    EXPECT_EQ(set_element3.element_index, -1);
    EXPECT_EQ(set_element3.number_of_all_elements, all_elements);
}

TEST(SetElement, IntersectionWith) {
    std::size_t all_elements = 3;
    auto set_element1 = make_shared_set_element(1, all_elements);
    auto set_element2 = make_shared_set_element(2, all_elements);
    auto set_element3 = make_shared_set_element(1, all_elements);

    auto result = std::static_pointer_cast<SetElement>(set_element1->intersection_with(set_element2));
    EXPECT_EQ(result->element_index, -1);
    EXPECT_TRUE(result->is_empty());

    result = std::static_pointer_cast<SetElement>(set_element1->intersection_with(set_element3));
    EXPECT_EQ(result->element_index, 1);
    EXPECT_FALSE(result->is_empty());
}

TEST(SetElement, Complement) {
    std::size_t all_elements = 3;
    auto set_element1 = make_shared_set_element(1, all_elements);
    auto set_element2 = make_shared_set_element(2, all_elements);

    auto result = set_element1->complement();
    EXPECT_EQ(result->size(), 2);
    EXPECT_EQ(result->count(set_element1), 0);
    EXPECT_EQ(result->count(set_element2), 1);
}

TEST(Set, Simplify){
    std::size_t all_elements = 3;
    auto set_element1 = make_shared_set_element(1, all_elements);
    auto set_element2 = make_shared_set_element(2, all_elements);
    auto sets = make_shared_simple_set_set();
    sets->insert(set_element1);
    auto set = make_shared_set(sets, all_elements);
    auto result = set->simplify();
    EXPECT_EQ(result->simple_sets->size(), 1);
}

TEST(Set, MakeNewEmpty) {
    std::size_t all_elements = 3;
    auto set_element1 = make_shared_set_element(1, all_elements);
    auto set_element2 = make_shared_set_element(2, all_elements);
    auto sets = make_shared_simple_set_set();
    sets->insert(set_element1);
    sets->insert(set_element2);
    auto set = make_shared_set(sets, all_elements);
    auto result = set->make_new_empty();

}


TEST(Set, Constructor) {
    std::size_t all_elements = 3;
    auto set_element1 = make_shared_set_element(1, all_elements);
    auto set_element2 = make_shared_set_element(2, all_elements);
    auto sets = make_shared_simple_set_set();
    sets->insert(set_element1);
    sets->insert(set_element2);
    auto set = make_shared_set(sets, all_elements);
    //EXPECT_EQ(set->simple_sets, sets);
    //EXPECT_EQ(set->number_of_all_elements, all_elements);
    EXPECT_EQ(set->simple_sets->size(), 2);
    auto b = set->simplify();
    auto b2 = b->simplify();
    EXPECT_EQ(b2->simple_sets->size(), 2);
    auto a = set->complement();

    EXPECT_EQ(a->simple_sets->size(), 1);
}

TEST(Set, UnionWith){
    auto all_elements = 3;
    auto a = std::static_pointer_cast<AbstractCompositeSet>(make_shared_set(all_elements));
    auto element = make_shared_set_element(0, all_elements);
    auto a_ = a->union_with(element);
    EXPECT_EQ(a_->simple_sets->size(), 1);
}

TEST(SetElement, EqualSetElementsHashAlike) {
    EXPECT_EQ(make_shared_set_element(1, 3)->hash(), make_shared_set_element(1, 3)->hash());
}

TEST(SetElement, PositionOutsideTheCollectionIsRejected) {
    EXPECT_THROW(SetElement(3, 3), std::invalid_argument);
}

TEST(SetElement, ElementsOfCollectionsOfDifferentSizesDiffer) {
    EXPECT_FALSE(*make_shared_set_element(1, 3) == *make_shared_set_element(1, 4));
}

TEST(SetElement, ElementsOfSmallerCollectionsComeFirst) {
    EXPECT_TRUE(*make_shared_set_element(2, 3) < *make_shared_set_element(1, 4));
    EXPECT_FALSE(*make_shared_set_element(1, 4) < *make_shared_set_element(2, 3));
}
