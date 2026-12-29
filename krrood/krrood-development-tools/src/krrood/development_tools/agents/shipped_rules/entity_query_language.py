"""
The rules on writing Entity Query Language queries.
"""

from __future__ import annotations

from basstler.code_rules.rule import Section


class EntityQueryLanguageRules(Section):
    """
    The rules on writing Entity Query Language queries.
    """

    ARTICLE_MATCHES_ITS_ENTITY = (
        "Pick `a` or `an` so the query reads "
        "as correct English with the entity it quantifies: `a(Drawer)` and "
        "`an(Interval.around)`, never `an(Drawer)` or `a(Interval.around)`"
    )
