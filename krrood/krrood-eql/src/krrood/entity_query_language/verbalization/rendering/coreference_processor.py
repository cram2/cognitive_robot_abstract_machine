"""
Referring back to what a verbalization already mentioned, so repeated mentions corefer.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing_extensions import Dict, Iterable
import uuid

from krrood.entity_query_language.verbalization.fragments.base import (
    apply_subject_verb_agreement,
    Clause,
    map_structural_children,
    NounPhrase,
    OwnedAttributes,
    PhraseFragment,
    PossessiveChain,
    VerbalizationFragment,
)
from krrood.entity_query_language.verbalization.navigation_path import PathStep
from krrood.entity_query_language.verbalization.fragments.features import (
    Definiteness,
    GrammaticalNumber,
)
from krrood.entity_query_language.verbalization.microplanning.possessive import (
    attribute_fragment,
    chain_head_number,
    coordinated_genitive,
    possessive_path,
    pronominal_path,
)
from krrood.entity_query_language.verbalization.microplanning.referring import (
    DistinguisherIndex,
    AlternativeDistinguisher,
    OrdinalDistinguisher,
)
from krrood.entity_query_language.verbalization.rendering.discourse import (
    DiscourseView,
    EMPTY_DISCOURSE,
)
from krrood.entity_query_language.verbalization.vocabulary.english import (
    Pronouns,
    Punctuation,
)
from krrood.entity_query_language.verbalization.rendering.passes import RealizationPass


@dataclass(kw_only=True)
class SubjectFrame:
    """
    One entry of the coreference pass's subject stack — the current pronoun-
    eligible subject.
    """

    subject_id: uuid.UUID | None
    """The subject's referent id, or ``None`` for a scope with no single subject (e.g. ``SetOf``)."""

    number: GrammaticalNumber = GrammaticalNumber.SINGULAR
    """
    The subject's grammatical number — selects *"its"* (singular) vs.

    *"their"* (plural). Filled from the subject's own noun phrase when
    the pass walks it (rules supply no number).
    """


@dataclass(kw_only=True)
class CoreferenceProcessor(RealizationPass):
    """
    Resolve every referring noun phrase in document order (first / repeat / pronoun) — the one
    place the discourse (coreference) decision is made.

    A referring expression is named differently each time it appears: an indefinite first mention
    (*"a Robot"*), a definite subsequent mention (*"the Robot"*), or a pronoun (*"its …"*) when it
    is the current discourse subject. Rules emit the first-mention form; this pass walks the
    finished tree in document order, tracking which referents have been introduced and which is
    the current subject, and downgrades every repeat mention to a definite reference (dropping the
    first-mention modifiers, keeping the head label) or a pronoun.

    The discourse subject is **not** marked by the rules: each fragment carries the EQL node it was
    built from (its ``source``), and this pass asks the :class:`DiscourseView` who the focus of a
    query-sourced fragment is. So a scope opens wherever a query node's fragment appears, and the
    rules emit only structure + identity.

    Stateful per pass: the walk threads ``_seen`` and ``_subject_stack``.

    Reference: :cite:t:`reiter2000building` — referring-expression generation as a microplanning subtask;
    :cite:t:`gatt2009simplenlg` — ordered realisation stages.

    Both chains rooted at the Employee subject are downgraded to the pronoun *its*:

    >>> employee = variable(Employee, [])
    >>> verbalize_expression(an(entity(employee).where(employee.salary > employee.starting_salary)))
    'Find an Employee such that its salary is greater than its starting_salary'
    """

    discourse: DiscourseView = EMPTY_DISCOURSE
    """
    The focus-per-scope view, consulted to open a scope at a query-sourced
    fragment.
    """

    distinguisher_index: DistinguisherIndex = field(default_factory=DistinguisherIndex)
    """
    Same-noun-group disambiguation (*"another Robot"*, *"a second Robot"*), assigned
    lazily as this pass first encounters each referent, in discourse order — the pre-scan
    only knows which referents share a noun and how many there are, not which will be
    said first.
    """

    previously_introduced_referents: Iterable[uuid.UUID] = ()
    """
    Referents introduced by *prior* builds sharing the same context, so the
    same expression verbalized twice against one context reads *"a Robot"* then
    *"the Robot"* — treated as already-mentioned before the walk begins.
    """

    _seen: set[uuid.UUID] = field(init=False, default_factory=set)
    """
    Referent ids already mentioned at the current point of the walk.
    """

    _subject_stack: list[SubjectFrame] = field(init=False, default_factory=list)
    """
    Stack of :class:`SubjectFrame` entries — the number selects
    *"its"*/*"their"*.
    """

    _center: uuid.UUID | None = field(init=False, default=None)
    """
    The local centre — the grammatical subject of the immediately preceding
    clause (see :meth:`_chain_topic`).

    The next chain's attribute on that referent pronominalises to *"its
    …"*; a clause about something else (or one headed by an attribute)
    clears it, so *"its"* binds only to the referent that was the
    subject just before (centering theory, Grosz/Joshi/Weinstein 1995).
    """

    def process(self, *, fragment: VerbalizationFragment) -> VerbalizationFragment:
        """
        :param fragment: Root of the fragment tree.
        :return: A new tree with referring noun phrases resolved (first / repeat / pronoun), seeded
            with the referents from prior builds (:attr:`previously_introduced_referents`).

        Verbalizing one expression twice against a shared context reads *"a Robot"* then *"the
        Robot"* — the second build's referents were seeded from the first:

        >>> from krrood.entity_query_language.verbalization.context import MicroplanningServices
        >>> from krrood.entity_query_language.verbalization.verbalizer import EQLVerbalizer
        >>> from krrood.entity_query_language.verbalization.fragments.base import flatten_fragment_to_plain_text
        >>> robot = variable(Robot, [])
        >>> query = a(entity(robot))
        >>> shared = MicroplanningServices.from_expression(expression=robot)
        >>> flatten_fragment_to_plain_text(EQLVerbalizer().build(expression=query, services=shared))
        'Find a Robot'
        >>> flatten_fragment_to_plain_text(EQLVerbalizer().build(expression=query, services=shared))
        'Find the Robot'
        """
        self._seen = set(self.previously_introduced_referents)
        self._subject_stack = []
        self._center = None
        return self._walk(fragment=fragment)

    def _walk(self, *, fragment: VerbalizationFragment) -> VerbalizationFragment:
        """Document-order rebuild, threading the accumulating discourse state.

        A fragment built from a query node opens a discourse scope whose focus the
        :class:`DiscourseView` supplies (``None`` suppresses pronominalisation, e.g. a set-of).

        Here it is :meth:`_walk` that opens the Mission's scope, so the *it* in *the Robot to which
        it is assigned* resolves to the in-scope Mission subject (with no scope open, that *it* would
        instead re-name the whole *a Mission*):

        >>> mission = variable(Mission, [])
        >>> verbalize_expression(a(entity(mission).where(mission.assigned_to.battery > 50)))
        'Find a Mission such that the battery of the Robot to which it is assigned is greater than 50'
        """
        if self.discourse.is_scope(source=fragment.source):
            self._subject_stack.append(
                SubjectFrame(subject_id=self.discourse.focus_of(source=fragment.source))
            )
            try:
                return self._dispatch(fragment=fragment)
            finally:
                self._subject_stack.pop()
        return self._dispatch(fragment=fragment)

    def _dispatch(self, *, fragment: VerbalizationFragment) -> VerbalizationFragment:
        """Resolve *fragment* by kind (the scope, if any, is already on the stack).

        Its contribution is the routing: each possessive chain (*its salary*, *its starting_salary*)
        is sent to :meth:`_possessive_chain`; a plain structural node would instead be rebuilt around
        its recursed children.

        >>> employee = variable(Employee, [])
        >>> verbalize_expression(an(entity(employee).where(employee.salary > employee.starting_salary)))
        'Find an Employee such that its salary is greater than its starting_salary'
        """
        match fragment:
            case NounPhrase():
                return self._noun_phrase(noun_phrase=fragment)
            case PossessiveChain():
                return self._possessive_chain(possessive_chain=fragment)
            case OwnedAttributes():
                return self._owned_attributes(owned=fragment)
            case Clause():
                return self._subject_clause(clause=fragment)
            case PhraseFragment(parts=[PossessiveChain(), *_]):
                return self._predicate_clause(clause=fragment)
            case _:
                rebuilt = map_structural_children(
                    fragment, lambda fragment: self._walk(fragment=fragment)
                )
                return rebuilt if rebuilt is not None else fragment

    def _predicate_clause(self, *, clause: PhraseFragment) -> VerbalizationFragment:
        """A clause led by its subject chain (*"<subject> <copula> <value>"* — a comparator
        predicate or a *"… is between …"* range) whose finite copula agrees with that subject.

        The build tags the copula singular; coreference is what may realise the subject as a plural
        population (*"their batteries"*), distributing a scalar attribute over the quantified
        variable. Since that population reading is decided here — with the pronominalisation — the
        copula's agreement is decided here too, in one place, rather than pre-baked into the
        quantifier rule (which cannot know whether the body's grammatical subject is the variable).
        A singular subject leaves the copula untouched, so every plain predicate is unaffected.

        Both surfaces agree off the same plural subject (*"are"* / *"are between"*):

        >>> robot = variable(Robot, [])
        >>> verbalize_expression(for_all(robot, robot.battery > 0))
        'for all Robots, their batteries are greater than 0'
        >>> robot = variable(Robot, [])
        >>> verbalize_expression(for_all(robot, and_(robot.battery > 10, robot.battery < 90)))
        'for all Robots, their batteries are between 10 and 90'
        """
        subject_number = self._clause_subject_number(subject=clause.parts[0])
        rebuilt = map_structural_children(
            clause, lambda fragment: self._walk(fragment=fragment)
        )
        if subject_number is GrammaticalNumber.PLURAL:
            return self._with_agreed_copula(clause=rebuilt, number=subject_number)
        return rebuilt

    def _clause_subject_number(
        self, *, subject: VerbalizationFragment
    ) -> GrammaticalNumber:
        """:return: The grammatical number the clause's subject is realised with — plural only when
        a pronominalised chain distributes a scalar leaf over a plural population (*"their
        batteries"*); singular for every other subject (a deeper chain, a non-pronominalised one, or
        a plain noun phrase the build already agreed)."""
        if not isinstance(subject, PossessiveChain) or not self._pronominalises(
            possessive_chain=subject
        ):
            return GrammaticalNumber.SINGULAR
        return chain_head_number(subject.parts, self._subject_stack[-1].number)

    def _subject_clause(self, *, clause: Clause) -> VerbalizationFragment:
        """A part-of-speech predicate clause (*"<subject> <verb/copula> …"* built by
        :func:`~krrood.entity_query_language.verbalization.vocabulary.parts_of_speech.clause`).

        When the leading constituent is the current discourse subject, it pronominalises to the
        nominative *"it"* / *"they"* and the finite verb or copula agrees with that subject's number
        (*"is"* → *"are"*, *"works"* → *"work"*); otherwise the clause is rebuilt unchanged, so a
        plain predicate and a top-level mention are untouched. A clause whose subject is a navigation
        chain defers to :meth:`_predicate_clause` (the *"its/their …"* path).

        The body's subject is the quantified population, so it reads *"they"* and the copula agrees:

        >>> location = variable(Location, [])
        >>> robot = variable(Robot, [])
        >>> verbalize_expression(for_all(location, IsReachable(location=location, body=robot)))
        'for all Locations, they are reachable for a Robot'
        """
        subject = clause.parts[0]
        if isinstance(subject, PossessiveChain):
            return self._predicate_clause(clause=clause)
        number = self._subject_pronoun_number(subject=subject)
        if number is None:
            rebuilt = map_structural_children(
                clause, lambda fragment: self._walk(fragment=fragment)
            )
            return rebuilt if rebuilt is not None else clause
        pronoun = Pronouns.nominative(number=number).as_fragment()
        agreed_rest = [
            apply_subject_verb_agreement(self._walk(fragment=part), number)
            for part in clause.parts[1:]
        ]
        return replace(clause, parts=[pronoun, *agreed_rest])

    def _subject_pronoun_number(
        self, *, subject: VerbalizationFragment
    ) -> GrammaticalNumber | None:
        """:return: The number to pronominalise the clause subject with — the in-scope subject's
        number when *subject* is the current, already-introduced discourse subject, else ``None``
        (leaving the subject as its first/repeat noun-phrase mention)."""
        if not isinstance(subject, NounPhrase) or subject.referent_id is None:
            return None
        if subject.referent_id not in self._seen:
            return None
        if (
            not self._subject_stack
            or self._subject_stack[-1].subject_id != subject.referent_id
        ):
            return None
        return self._subject_stack[-1].number

    @staticmethod
    def _with_agreed_copula(
        *, clause: PhraseFragment, number: GrammaticalNumber
    ) -> VerbalizationFragment:
        """:return: *clause* with its finite copula tagged *number* (*"is"* → *"are"* once the
        morphology pass realises it). Only the operator slot's leading copula inflects — the subject
        and value (and any copula nested in a relative clause on either) are left untouched.
        """
        return replace(
            clause,
            parts=[apply_subject_verb_agreement(part, number) for part in clause.parts],
        )

    def _owned_attributes(self, *, owned: OwnedAttributes) -> VerbalizationFragment:
        """:return: the owner's attributes as the possessive *"its/their <attrs>"* when the owner is
        the current subject, else the genitive *"the <attrs> of <owner>"* — the same pronominalise vs.
        spell-out choice :meth:`_possessive_chain` makes for a navigation chain, but for a coordinated
        attribute list whose owner has no further hops (e.g. a *"predict"* point on the selection).

        >>> robot = a(Robot)(name="R2", operational=True)
        >>> verbalize_expression(robot, backend=ProbabilisticBackend())  # doctest: +NORMALIZE_WHITESPACE
        "Generate a Robot and predict its battery value given that the name and
        operational of the Robot are 'R2' and True respectively"
        """
        if self._owner_is_subject(owned=owned):
            possessive = Pronouns.possessive(
                number=self._subject_stack[-1].number
            ).as_fragment()
            return PhraseFragment(
                parts=[possessive, self._walk(fragment=owned.attributes)]
            )
        return coordinated_genitive(
            [self._walk(fragment=owned.attributes)],
            self._walk(fragment=owned.owner_fragment),
        )

    def _owner_is_subject(self, *, owned: OwnedAttributes) -> bool:
        """:return: whether *owned*'s owner is the current, already-introduced subject — the gate
        selecting the possessive *"its <attrs>"* over the genitive (the :class:`OwnedAttributes`
        analogue of :meth:`_pronominalises`)."""
        if owned.owner_referent_id is None or owned.owner_referent_id not in self._seen:
            return False
        return (
            bool(self._subject_stack)
            and self._subject_stack[-1].subject_id == owned.owner_referent_id
        )

    def _possessive_chain(
        self, *, possessive_chain: PossessiveChain
    ) -> VerbalizationFragment:
        """:return: The chain as *"its/their …"* when its root is the current subject (the
        pronoun agreeing with the subject's number — *"their"* for a plural population), else as
        the possessive *"the … of <root>"* (resolving the root noun phrase for first/subsequent
        mention).

        The built chain is walked, not returned raw: a relational hop emits a referring noun phrase
        (*"the Robot to which it is assigned"*), so the walk resolves its first/repeat mention — a
        second mention of the same navigation reduces to a bare *"the Robot"*.

        After resolving, the centre advances to this clause's subject — unless the clause was itself
        an *"its …"* continuation of the current centre, which *keeps* it (a centering CONTINUE), so
        a run of attributes on one referent stays uniformly pronominal (*"its battery … its
        power"*) rather than mixing *"its battery … the power of the Robot"*.

        Its contribution here is choosing the chain's form: it renders this one through the relational
        hop as *the Robot to which it is assigned* (not a pronoun — the Robot is not the subject) and
        advances the centre to that Robot:

        >>> mission = variable(Mission, [])
        >>> verbalize_expression(a(entity(mission).where(mission.assigned_to.battery > 50)))
        'Find a Mission such that the battery of the Robot to which it is assigned is greater than 50'
        """
        reduced_quantity = self._reduced_selected_quantity(
            possessive_chain=possessive_chain
        )
        if reduced_quantity is not None:
            resolved = reduced_quantity
        elif (
            built := self._relational_possessive(possessive_chain=possessive_chain)
        ) is not None:
            # An "its …" continuation keeps the centre it referred to.
            return self._walk(fragment=built)
        elif self._pronominalises(possessive_chain=possessive_chain):
            subject_number = self._subject_stack[-1].number
            resolved = self._walk(
                fragment=pronominal_path(possessive_chain.parts, subject_number)
            )
        else:
            resolved = self._walk(
                fragment=possessive_path(
                    possessive_chain.parts, possessive_chain.root_fragment
                )
            )
        self._center = self._chain_topic(parts=possessive_chain.parts)
        return resolved

    def _reduced_selected_quantity(
        self, *, possessive_chain: PossessiveChain
    ) -> VerbalizationFragment | None:
        """A query's selected / measured quantity (an aggregation's measured attribute) spells out
        in full where it is first named — *"the average of the battery of the Robot to which a
        Mission is assigned"* — and a later mention of that same quantity (a WHERE on the very
        attribute being aggregated) reduces to a bare *"the battery"* rather than repeating it.

        :return: The bare definite attribute on a repeat of the selected quantity, or ``None`` when
            the chain is not a selected quantity (or is its first mention, recorded here).

        The measured ``battery`` spells out in full where the aggregation names it, and the WHERE on
        that same attribute reduces to a bare *"the battery"*:

        >>> mission = variable(Mission, [])
        >>> verbalize_expression(an(entity(max(mission.assigned_to.battery)).where(mission.assigned_to.battery > 5)))
        'Find the maximum of the battery of the Robot to which a Mission is assigned such that the battery is greater than 5'
        """
        if not self.discourse.is_selected_quantity(node_id=possessive_chain.node_id):
            return None
        if possessive_chain.node_id not in self._seen:
            self._seen.add(possessive_chain.node_id)
            return None
        return NounPhrase(
            head=attribute_fragment(possessive_chain.parts[-1]),
            definiteness=Definiteness.DEFINITE,
        )

    @staticmethod
    def _outermost_relation(*, parts: list[PathStep]) -> tuple[uuid.UUID, list] | None:
        """:return: ``(referent_id, tail)`` for the chain's outermost relational hop — the related
        entity it introduces and the attributes hanging off it — or ``None`` when the chain has no
        relational hop (or it carries no referent id).

        It singles out the *assigned_to* hop and the Robot it introduces — the related entity the
        pass goes on to centre on (so a later attribute of that Robot can read *its …*). The *it* in
        *to which it is assigned* is the Mission subject, pied-piped into the relative clause:

        >>> mission = variable(Mission, [])
        >>> verbalize_expression(a(entity(mission).where(mission.assigned_to.battery > 50)))
        'Find a Mission such that the battery of the Robot to which it is assigned is greater than 50'
        """
        for index in reversed(range(len(parts))):
            if parts[index].is_relation:
                referent_id = parts[index].relation.referent_id
                return (
                    None if referent_id is None else (referent_id, parts[index + 1 :])
                )
        return None

    def _chain_topic(self, *, parts: list[PathStep]) -> uuid.UUID | None:
        """:return: The referent the clause just said is grammatically *about* — the head of its
        subject noun phrase — to carry forward as the local centre for *"its …"*.

        A relational referent is the subject head only when nothing is predicated of an attribute of
        it: a boolean predicative (*"the Robot to which it is assigned is operational"*) or a bare
        relational mention. A genitive attribute (*"the **battery** of the Robot …"*) is itself the
        subject head and displaces the referent — so a following attribute of that referent is not
        *"its power"* (which a reader would bind to the battery) but spells out *"the power of the
        Robot"*. This is also why an aggregation's measured quantity (*"the average of the battery
        …"*) clears the centre: the battery heads the phrase, not the Robot. ``None`` when no
        relational referent heads the clause.

        After *the Robot to which it is assigned is operational* (a boolean predicative, so the Robot
        heads the clause), :meth:`_chain_topic` carries that Robot forward as the centre — which is
        why the next clause's attribute reads *its battery* rather than *the battery of the Robot*:

        >>> mission = variable(Mission, [])
        >>> verbalize_expression(a(entity(mission).where(and_(mission.assigned_to.operational, mission.assigned_to.battery > 50))))
        'Find a Mission such that the Robot to which it is assigned is operational, and its battery is greater than 50'
        """
        relation = self._outermost_relation(parts=parts)
        if relation is None:
            return None
        referent_id, tail = relation
        return referent_id if not tail else None

    def _relational_possessive(
        self, *, possessive_chain: PossessiveChain
    ) -> VerbalizationFragment | None:
        """An attribute reached *through* the local centre reads as *"its <attribute>"* rather than
        re-naming the referent — after *"the Robot to which it is assigned is operational"* a
        following *"the battery of the Robot"* becomes *"its battery"*.

        The centre is the *subject* of the clause just said (see :meth:`_chain_topic`), so *"its"*
        binds where a reader binds it — to that subject — and never to an attribute that merely
        happened to be named more recently.

        :return: The pronominalised tail, or ``None`` when the chain's relational referent is not the
            current centre (leaving the subject / possessive forms to apply).

        This is the step that produces the second clause's *its battery*: the Robot was made the
        centre by the first clause, so its following attribute pronominalises instead of repeating
        *the battery of the Robot*:

        >>> mission = variable(Mission, [])
        >>> verbalize_expression(a(entity(mission).where(and_(mission.assigned_to.operational, mission.assigned_to.battery > 50))))
        'Find a Mission such that the Robot to which it is assigned is operational, and its battery is greater than 50'
        """
        relation = self._outermost_relation(parts=possessive_chain.parts)
        if relation is None:
            return None
        referent_id, tail = relation
        if referent_id != self._center or not tail:
            return None
        return pronominal_path(tail, GrammaticalNumber.SINGULAR)

    def _pronominalises(self, *, possessive_chain: PossessiveChain) -> bool:
        """:return: ``True`` when the chain root is the current, already-introduced subject.

        It is the gate that decides pronominalisation: returning ``True`` for each chain rooted at the
        Employee subject is what renders *its salary* / *its starting_salary* instead of *the salary
        of the Employee*.

        :param possessive_chain: The navigation chain to test.

        >>> employee = variable(Employee, [])
        >>> verbalize_expression(an(entity(employee).where(employee.salary > employee.starting_salary)))
        'Find an Employee such that its salary is greater than its starting_salary'
        """
        if (
            possessive_chain.root_referent_id is None
            or possessive_chain.root_referent_id not in self._seen
        ):
            return False
        return (
            bool(self._subject_stack)
            and self._subject_stack[-1].subject_id == possessive_chain.root_referent_id
        )

    def _noun_phrase(self, *, noun_phrase: NounPhrase) -> VerbalizationFragment:
        """Every mention (singular or plural) marks its referent introduced.  A repeat **singular**
        mention is reduced to its head — dropping the first-mention modifiers and keeping the head
        label (*"a Robot, where …"* → *"the Robot"*, *"another Robot, to which …,"* → *"the other
        Robot"*).  A plural mention (*"Robots"*) only introduces the referent (it never carries an
        article).  A referent whose noun is shared with another is first distinguished
        (:meth:`_distinguished`) — *"another Robot"* / *"a second Robot"*.

        :return: The resolved referring noun phrase (first / repeat), or the non-referring noun
            phrase rebuilt around its recursed children.
        """
        if noun_phrase.referent_id is None:
            return self._rebuilt(noun_phrase=noun_phrase)
        noun_phrase = self._distinguished(noun_phrase=noun_phrase)
        self._record_subject_number(noun_phrase=noun_phrase)
        repeat = noun_phrase.referent_id in self._seen
        self._seen.add(noun_phrase.referent_id)
        if repeat and noun_phrase.number is GrammaticalNumber.SINGULAR:
            return self._reduced(noun_phrase=noun_phrase)
        return self._rebuilt(noun_phrase=noun_phrase)

    def _distinguished(self, *, noun_phrase: NounPhrase) -> NounPhrase:
        """Stamp the disambiguating feature (:class:`~…microplanning.referring.Distinguisher`) on a
        referent whose noun is shared with another referent, assigned lazily in the order referents
        are first encountered during this walk
        (:meth:`~…microplanning.referring.DistinguisherIndex.distinguisher_for`) — a relational
        referent arrives as a definite *"the Robot to which …"* and, if it is the second of a
        collision, becomes *"the other Robot to which …"*; a variable arrives indefinite and
        becomes *"another Robot"*.

        :return: *noun_phrase* unchanged when it is alone in its noun group, else stamped with
            ``alternative`` or ``ordinal`` — its own definiteness is untouched, so the determiner
            pass realises *"another"*/*"a second"* on an indefinite first mention and *"the
            other"*/*"the second"* on a definite one. A distinguished head that also carries a
            relative clause becomes non-restrictive, set off by commas — it is now identified by
            its distinguisher, not solely by the clause.

        It is the step that tells the two same-noun Robots apart: the second-encountered gets its
        pair distinguisher — *"another"* in *"a Robot … another Robot"*:

        >>> robot_one, robot_two = variable(Robot, []), variable(Robot, [])
        >>> verbalize_expression(a(entity(robot_one).where(robot_one.battery > robot_two.battery)))
        'Find a Robot whose battery is greater than the battery of another Robot'
        """
        if noun_phrase.referent_id is None:
            return noun_phrase
        distinguisher = self.distinguisher_index.distinguisher_for(
            referent_id=noun_phrase.referent_id
        )
        if distinguisher is None:
            return noun_phrase
        # A distinguished head is identified by its determiner, so a relative clause on it is
        # non-restrictive and is set off by commas. The trailing comma never dangles: a collision
        # requires two same-noun relational referents, which only arise inside a predicate
        # (genitive owner / "is <attribute>" subject), so following text always supplies the
        # post-comma space.
        modifiers = (
            self._comma_framed(modifiers=noun_phrase.modifiers)
            if noun_phrase.relative_clause
            else noun_phrase.modifiers
        )
        return replace(
            noun_phrase,
            alternative=isinstance(distinguisher, AlternativeDistinguisher),
            ordinal=(
                distinguisher.ordinal
                if isinstance(distinguisher, OrdinalDistinguisher)
                else None
            ),
            modifiers=modifiers,
        )

    @staticmethod
    def _comma_framed(
        *,
        modifiers: list[VerbalizationFragment],
    ) -> list[VerbalizationFragment]:
        """:return: *modifiers* set off by a leading and trailing comma, so a non-restrictive relative
        clause reads *"the other Robot, to which its secondary is assigned, is …"*. The comma's
        :attr:`Spacing.LEFT` lets the orthography pass hug it to the preceding token."""
        comma = Punctuation.COMMA.as_fragment()
        return [comma, *modifiers, comma]

    def _reduced(self, *, noun_phrase: NounPhrase) -> VerbalizationFragment:
        """:return: A repeat mention reduced to its head — the first-mention modifiers dropped — as
        a definite reference (*"the Robot"*), preserving any distinguishing feature already
        stamped by :meth:`_distinguished` (*"the other Robot"*, *"the second Robot"*) so a
        distinguished referent stays told apart on every later mention. A disjunctive head's
        :attr:`~…fragments.base.NounPhrase.additional_heads` carry over too (*"the Circle or the
        Square"*).

        Verbalizing one expression twice against a shared context reduces the repeat to *"the Robot"*:

        >>> from krrood.entity_query_language.verbalization.context import MicroplanningServices
        >>> from krrood.entity_query_language.verbalization.verbalizer import EQLVerbalizer
        >>> from krrood.entity_query_language.verbalization.fragments.base import flatten_fragment_to_plain_text
        >>> robot = variable(Robot, [])
        >>> query, shared = a(entity(robot)), MicroplanningServices.from_expression(expression=robot)
        >>> _ = EQLVerbalizer().build(expression=query, services=shared)
        >>> flatten_fragment_to_plain_text(EQLVerbalizer().build(expression=query, services=shared))
        'Find the Robot'
        """
        return NounPhrase(
            head=self._walk(fragment=noun_phrase.head),
            additional_heads=[
                self._walk(fragment=additional)
                for additional in noun_phrase.additional_heads
            ],
            number=noun_phrase.number,
            definiteness=Definiteness.DEFINITE,
            referent_id=noun_phrase.referent_id,
            alternative=noun_phrase.alternative,
            ordinal=noun_phrase.ordinal,
        )

    def _record_subject_number(self, *, noun_phrase: NounPhrase) -> None:
        """If this noun phrase *is* an enclosing scope's subject, record its grammatical number on
        that frame — the subject is rendered before the chains that refer to it, so the number
        (*"its"*/*"their"*) is known by the time pronominalisation is decided. Rules supply none.

        A plural subject records a plural number, so its possessive reads *"their"*:

        >>> employee = variable(Employee, [])
        >>> verbalize_expression(an(entity(employee).ordered_by(variable=employee.salary)))
        'Report Employees ordered by their salaries from lowest to highest'
        """
        for frame in reversed(self._subject_stack):
            if frame.subject_id == noun_phrase.referent_id:
                frame.number = noun_phrase.number
                return

    def _rebuilt(self, *, noun_phrase: NounPhrase) -> NounPhrase:
        """Rebuild *noun_phrase* with its head and modifiers recursed (document order preserved).

        A referring noun phrase is the discourse subject *of its own modifiers*: a restrictive
        modifier predicates over the head, so a chain rooted at the head pronominalises (*"a Robot
        whose battery exceeds its threshold"*). This is inferred from structure — the modifiers
        slot — so rules never mark the scope.

        Its contribution is pushing the Employee as the subject *of its own modifiers*, so the chains
        inside the WHERE pronominalise to *its salary* / *its starting_salary* rather than re-naming
        the Employee:

        >>> employee = variable(Employee, [])
        >>> verbalize_expression(an(entity(employee).where(employee.salary > employee.starting_salary)))
        'Find an Employee such that its salary is greater than its starting_salary'
        """
        head = self._walk(fragment=noun_phrase.head)
        additional_heads = [
            self._walk(fragment=additional)
            for additional in noun_phrase.additional_heads
        ]
        if noun_phrase.referent_id is None or not noun_phrase.subject_of_modifiers:
            modifiers = [
                self._walk(fragment=modifier) for modifier in noun_phrase.modifiers
            ]
        else:
            self._subject_stack.append(
                SubjectFrame(
                    subject_id=noun_phrase.referent_id, number=noun_phrase.number
                )
            )
            try:
                modifiers = [
                    self._walk(fragment=modifier) for modifier in noun_phrase.modifiers
                ]
            finally:
                self._subject_stack.pop()
        return replace(
            noun_phrase,
            head=head,
            additional_heads=additional_heads,
            modifiers=modifiers,
        )
