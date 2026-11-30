"""
Tests of the common analysis structure's annotations.
"""

from __future__ import annotations

import robokudo.common_analysis_structure
import robokudo.types.annotation
import robokudo.types.scene


class TestCommonAnalysisStructureObject(object):
    """
    Tests of storing and filtering annotations in a :class:`CommonAnalysisStructure`.
    """

    cls = robokudo.common_analysis_structure.CommonAnalysisStructure

    def test_annotations(self):
        common_analysis_structure = self.cls()

        classification = robokudo.types.annotation.Classification()
        classification.source = "classifier"
        color1 = robokudo.types.annotation.SemanticColor()
        color1.color = "black"
        color2 = robokudo.types.annotation.SemanticColor()
        color2.color = "red"

        rs_obj = robokudo.types.scene.ObjectHypothesis()
        rs_obj.annotations.append(classification)
        rs_obj.annotations.append(color1)
        rs_obj.annotations.append(color2)

        classification_list = common_analysis_structure.filter_by_type(
            type_to_include=robokudo.types.annotation.Classification,
            input_list=rs_obj.annotations,
        )
        color_list = common_analysis_structure.filter_by_type(
            type_to_include=robokudo.types.annotation.SemanticColor,
            input_list=rs_obj.annotations,
        )

        assert len(classification_list) == 1
        assert len(color_list) == 2
        assert color_list[0] == color1
        assert color_list[1] == color2

    def test_ohs_with_criteria(self):
        common_analysis_structure = self.cls()

        classification = robokudo.types.annotation.Classification()
        classification.source = "classifier"
        classification.classname = "Spoon"
        color1 = robokudo.types.annotation.SemanticColor()
        color1.color = "black"
        color2 = robokudo.types.annotation.SemanticColor()
        color2.color = "red"

        rs_obj = robokudo.types.scene.ObjectHypothesis()
        rs_obj.annotations.append(classification)
        rs_obj.annotations.append(color1)
        rs_obj.annotations.append(color2)
        rs_obj2 = robokudo.types.scene.ObjectHypothesis()

        cl = common_analysis_structure.filter_by_type_and_criteria(
            type_to_include=robokudo.types.annotation.Classification,
            input_list=rs_obj.annotations,
            criteria={"classname": ("==", "Spoon")},
        )
        assert len(cl) == 1

        # Attribute checking is case-sensitive!
        cl = common_analysis_structure.filter_by_type_and_criteria(
            type_to_include=robokudo.types.annotation.Classification,
            input_list=rs_obj2.annotations,
            criteria={"classname": ("==", "spoon")},
        )
        assert len(cl) == 0

        # Other Object without annotations
        cl = common_analysis_structure.filter_by_type_and_criteria(
            type_to_include=robokudo.types.annotation.Classification,
            input_list=rs_obj2.annotations,
            criteria={"classname": ("==", "Spoon")},
        )
        assert len(cl) == 0

        cl = common_analysis_structure.filter_by_type_and_criteria(
            type_to_include=robokudo.types.annotation.SemanticColor,
            input_list=rs_obj.annotations,
            criteria={"color": ("==", "red")},
        )
        assert len(cl) == 1
