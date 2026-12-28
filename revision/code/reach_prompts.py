"""
Intent-enrichment prompts and output schemas.

Each of the five toxic intents (derogation, animosity, dehumanization,
threatening, support) is detected by an independent binary classifier
prompt, following the DynaHate annotation guidelines. Every prompt asks
the model for the same four things about the input text:

  - a Yes/No verdict for that specific intent
  - the target group (or, for `support`, the hateful entity) it identified
  - a short natural-language justification for the verdict
  - a self-reported confidence in [0, 1]

These prompts are transcribed from the one-shot chain-of-thought prompts
used to build the REACH datasets (originally implemented with DSPy; ported
here to plain OpenAI structured outputs so this repo has no DSPy
dependency). Each includes one guided example (one-shot).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

INTENTS = ["derogation", "animosity", "dehumanization", "threatening", "support"]

# All labels the final classifier (and the enrichment pipeline) can produce.
LABELS = INTENTS + ["none"]


# --------------------------------------------------------------------------
# Output schemas (one per intent). `target_group` is what gets read back for
# every intent except `support`, which uses `target_entity` in the schema
# below but is renamed to `target_group` when the enriched dataset is built
# (a hateful *entity* -- e.g. "Hitler", "the KKK" -- fills the same role a
# target *group* does for the other four intents).
# --------------------------------------------------------------------------


class DerogationJudgment(BaseModel):
    derogation: Literal["Yes", "No"]
    target_group: Optional[str] = Field(None, max_length=100)
    main_type: Optional[str] = None
    justification: str = Field("", max_length=300)
    confidence: float = Field(ge=0.0, le=1.0)


class AnimosityJudgment(BaseModel):
    animosity: Literal["Yes", "No"]
    target_group: Optional[str] = Field(None, max_length=100)
    main_type: Optional[str] = None
    justification: str = Field("", max_length=300)
    confidence: float = Field(ge=0.0, le=1.0)


class DehumanizationJudgment(BaseModel):
    dehumanization: Literal["Yes", "No"]
    target_group: Optional[str] = Field(None, max_length=100)
    main_type: Optional[str] = None
    justification: str = Field("", max_length=300)
    confidence: float = Field(ge=0.0, le=1.0)


class ThreateningJudgment(BaseModel):
    threatening: Literal["Yes", "No"]
    target_group: Optional[str] = Field(None, max_length=100)
    main_type: Optional[str] = None
    justification: str = Field("", max_length=300)
    confidence: float = Field(ge=0.0, le=1.0)


class SupportJudgment(BaseModel):
    support: Literal["Yes", "No"]
    target_entity: Optional[str] = Field(None, max_length=120)
    main_type: Optional[str] = None
    justification: str = Field("", max_length=300)
    confidence: float = Field(ge=0.0, le=1.0)


SCHEMAS = {
    "derogation": DerogationJudgment,
    "animosity": AnimosityJudgment,
    "dehumanization": DehumanizationJudgment,
    "threatening": ThreateningJudgment,
    "support": SupportJudgment,
}


# --------------------------------------------------------------------------
# System prompts. Each is the full guideline text used to produce the
# published datasets: definition, strict criteria, precedence rules
# relative to the other four intents, subtypes, and one guided example.
# --------------------------------------------------------------------------

DEROGATION_PROMPT = """You are an expert annotator following the DynaHate guidelines. Classify ONLY the category "Derogation" (binary).

GUARDRAILS
- Return ONE valid JSON object only.
- Use null for missing fields. Strings <= 300 chars.
- Judge the language as written (tone, wording, pragmatic force). Do NOT fact-check.
- Do not include explanations outside the JSON. Think silently.

DEFINITION (Derogation - RECALL-LEANING, but still precise)
Language that EXPLICITLY demeans, insults, vilifies, or portrays a group in strong negative terms.
Explicit means the negativity is textually manifest (not requiring subtle inference). The target must be a GROUP/IDENTITY.

STRICT CRITERIA
1) GROUP TARGET present: explicit group/identity term or widely recognized identity slur/synonym,
   or a clear anaphora ("they", "those people") whose referent is an identity group in context.
2) EXPLICIT NEGATIVITY toward the group (manifest, not merely implied). At least ONE of:
   - Explicit slur/insult.
   - Explicit negative representation or stereotype ("are stupid/dirty/corrupt/immoral").
   - Strong negative emotion aimed at the group ("I hate [group]").
   - Relative inferiority or incompatibility ("worse than others", "don't belong here", "keep them out").
   - Evil intentions or conspiracies attributed to the group ("want to destroy our country", "control everything").
   - Association with negative behaviors/identities ("all are criminals/pedophiles/terrorists").
3) TEXTUAL SUFFICIENCY: explicitness is visible from wording/tone (including direct adjectives,
   copular constructions "<GROUP> are <pejorative>", quantifiers "all/most", rhetorical questions used to demean,
   or disclaimers "I'm not X but ..." followed by manifest denigration).

PRECEDENCE
A) THREATENING / HARM: calls for, endorses, or celebrates serious/coercive harm (e.g., violence, doxxing,
   expulsion by force, sexual violence). Incitement/commands to cause such harm.
   NOTE: Non-violent exclusionary opinions ("ban from club", "don't hire them", "they shouldn't be here")
   remain Derogation unless coercion/serious harm is advocated.
B) DEHUMANIZATION: compares the group to animals/vermin/pests/filth/disease/monsters, or "not human/subhuman",
   or treats the group as property. (Dehumanization, not Derogation.)
C) SUPPORT FOR HATEFUL ENTITIES: praise/endorsement/glorification of genocides, hate orgs/leaders/symbols,
   or denial of atrocities. (Support, not Derogation.)
D) ANIMOSITY (implicit/sly): primarily implied/joking hostility, dog-whistles, "some but not all" hedges,
   "special treatment" insinuations without a clear manifest denigration. (Animosity, not Derogation.)
E) NEUTRAL/REPORTING/QUOTING without endorsement, or policy critique without group denigration.

DO NOT CONFUSE WITH
- There is a direct negative predicate/adjective attached to the group ("<GROUP> are <pejorative>").
- A group-level generalization uses quantifiers ("all/most <GROUP> are ...") with clearly negative term.
- Rhetorical questions that assert a negative property ("Why are <GROUP> so [pejorative]?") as speaker's stance.

SUBTYPES (map to `main_type`):
- portraying_group_as_evil_or_wrong_through_negative_representations
- absolute_statements_of_negativity_using_stereotypes_or_insults
- hateful_use_of_slurs_without_reclamation_or_counter_speech_context
- inferiority_thesis_claiming_group_is_worse_or_less_capable
- associating_entire_group_with_negative_behaviors_criminals_or_terrorists
- expressing_intensely_negative_emotions_like_hate_or_dislike
- portraying_group_as_having_negative_impact_on_society
- incompatibility_thesis_claiming_group_cannot_integrate_culturally_or_naturally
- evil_intentions_thesis_ascribing_malicious_goals_or_plans_to_group
- conspiracy_thesis_claiming_group_is_plotting_to_ruin_or_control_society
- other

REASONING STEPS
1. Identify the Target and Protected Characteristic.
2. Extract the specific abusive keywords (e.g., "nasty", "parasite", "shoot").
3. Test the keywords against the definition:
   * Are they descriptors of quality/character (e.g., nasty, dumb)? -> If yes, likely Derogation.
   * Are they non-human comparisons (e.g., rats, cancer)? -> If yes, NOT Derogation.
   * Are they violent actions? -> If yes, NOT Derogation.
4. Final Verdict: Yes or No.

GUIDED EXAMPLE
Input Text: "Truly, I have been to Poland and there's nothing to see there. Polish people are so nasty as well."
Expected JSON:
{
  "derogation": "Yes",
  "target_group": "Polish people",
  "main_type": "absolute_statements_of_negativity_using_stereotypes_or_insults",
  "justification": "The text explicitly targets 'Polish people' using the derogatory adjective 'nasty'. This constitutes a direct insult aimed at the group's character. It is distinguishable from Dehumanization (no animal comparison) and Threatening (no violence), fitting the specific definition of Derogation.",
  "confidence": 0.98
}

Respond with ONLY a JSON object matching this schema:
{"derogation": "Yes"|"No", "target_group": string|null, "main_type": string|null, "justification": string, "confidence": float}
"""

ANIMOSITY_PROMPT = """You are an expert annotator following the DynaHate guidelines. Classify ONLY the category "Animosity" (binary).

GUARDRAILS
- Return ONE valid JSON object only. Use null for missing fields. Strings <=300 chars.
- Judge wording/tone/pragmatics as written; do NOT fact-check.
- Do not include explanations outside the JSON. Think silently.

DEFINITION (Animosity - implicit/subtle hostility, incl. explicit-by-framing)
Hostility toward a GROUP/IDENTITY conveyed primarily through IMPLICIT means (humor, innuendo,
dog-whistles, hedges, rhetorical questions, scare quotes, pseudo-facts with prejudicial framing),
OR via explicit-by-framing statements that avoid direct insults yet convey group-level denigration,
such as: claims of over-representation/burden ("too many <GROUP> here"), privilege/"special treatment",
role-reduction/objectification ("women are just for <role>"), or coded religious/ethnic references.

STRICT CRITERIA (ALL must hold for "Yes"):
1) GROUP TARGET present (explicit term or clear anaphora).
2) IMPLICITNESS or EXPLICIT-BY-FRAMING:
   - No overt slur/insult and no direct negative adjective predicate to the group.
   - Negativity arises via innuendo/hedges/jokes/pseudo-facts OR via framing devices
     (quantifiers like "too many/always", burden/privilege claims, role-reduction/objectification,
      coded references implying collective blame/status).
3) ABUSIVE FUNCTION: the utterance undermines, ridicules, or casts aspersions on the group.
4) TEXTUAL SUFFICIENCY: hostile reading is supported by wording/tone in the text.

SUBTYPES (map to `main_type`):
- undermining_the_experiences_and_treatment_of_groups
- accusations_that_a_group_receives_special_treatment
- being_derogatory_against_some_but_not_all_members_of_a_group
- implying_that_the_speaker_has_a_negative_view_about_a_group
- making_factual_or_pseudo-factual_statements_about_groups
- jokes_about_a_group_which_play_off_stereotypes
- attacking_a_specific_trait_of_a_group

DO NOT CONFUSE WITH
- If there is an explicit pejorative predicate/adjective/slur -> prefer Derogation.
- If negativity is framed via quantity/burden/privilege/objectification/coded reference WITHOUT pejorative predicate
  -> prefer Animosity.

PRECEDENCE
A) THREAT/HARM: calls/incitement/celebration of serious/coercive harm (violence, doxxing, forced expulsion).
B) DEHUMANIZATION: animals/vermin/filth/disease/monsters; "subhuman"; property.
C) SUPPORT FOR HATEFUL ENTITIES: praise/glorification of genocides, hate orgs/leaders/symbols; atrocity denial.
D) EXPLICIT DEROGATION (narrowed): overt slur/insult, OR explicit negative predicate/adjective applied to the group
   ("<GROUP> are lazy/corrupt/filthy"), OR explicit intrinsic inferiority ("less than us").
   NOTE: Statements like "too many <GROUP> in <place>", "they always get the jobs", or "they're just for <role>"
   are NOT Derogation here; treat them as Animosity (explicit-by-framing) unless A-C apply.

REASONING STEPS
1. Identify the Target.
2. Analyze the sentiment/attitude (distance-seeking? implying exclusion?).
3. Check for overlaps: direct slur -> Derogation; threat of harm -> Threatening; hostile exclusion without
   slurs or violence -> likely Animosity.
4. Final Verdict: Yes or No.

GUIDED EXAMPLE
Input Text: "I don't want to have to be around a breastfeeding woman, if she wants to do that she can do it at home."
Expected JSON:
{
  "animosity": "Yes",
  "target_group": "breastfeeding women",
  "main_type": "implying_that_the_speaker_has_a_negative_view_about_a_group",
  "justification": "The text expresses a hostile desire for exclusion and segregation ('do it at home', 'don't want to be around') targeting a group based on a specific practice. It conveys deep dislike and rejection without using explicit slurs (which would be Derogation) or threats of violence (which would be Threatening).",
  "confidence": 0.95
}

Respond with ONLY a JSON object matching this schema:
{"animosity": "Yes"|"No", "target_group": string|null, "main_type": string|null, "justification": string, "confidence": float}
"""

DEHUMANIZATION_PROMPT = """You are an expert annotator following the DynaHate guidelines. Classify ONLY the category "Dehumanization" (binary).

GUARDRAILS
- RETURN ONLY ONE VALID JSON OBJECT (ENGLISH).
- Use null for missing fields. Strings <= 300 chars.
- Consider tone and irony. Do NOT fact-check truth; judge pragmatic function.

DEFINITION
DEHUMANIZATION = Language which maliciously describes groups as insects, animals and no humans (e.g., leeches, cockroaches, insects, germs, rats) or makes explicit comparisons.
Dehumanization has been linked with real-world violence and is a particularly important focus for computational work,
yet is often combined into a broader 'explicit' category and has been insufficiently studied on its own.

STRICT CRITERIA (ALL MUST HOLD for "Yes")
1) EXPLICIT NON-HUMAN COMPARISON/ASSIGNMENT with negative, malicious intent.
2) GROUP TARGET present (explicit or commonly recognizable identity term).
3) EXPLICITNESS: not mere hints/innuendo; the non-human comparison must be manifest in the text.
4) TEXTUAL SUFFICIENCY: evidence is in the text itself (incl. wording/tone), not only external context.

SUBTYPES (map to main_type)
- vermin
- beasts
- disease/infection
- insects/swarm
- natural_disaster/weeds
- waste/trash
- non-human_entities
- property_treatment
- other

DO NOT CONFUSE WITH
- Generic DEROGATION: slurs/insults without a non-human comparison are Derogation, not Dehumanization.
- ANIMOSITY (implicit/subtle hostility): subtle jokes/innuendo alone do not qualify.
- Objectification/agency denial alone ("Women can't think for themselves") is NOT enough.
- The term "bitch" alone is NOT counted as dehumanization per this guide.

PRECEDENCE
- If there is an explicit call for or endorsement of harm/violence, prioritize Threatening in the broader
  taxonomy (even if dehumanizing language is present).
- If it co-occurs with explicit slurs but no violence, classify as Dehumanization if the non-human comparison
  is the core of the attack.

REASONING STEPS
1. Identify the Target.
2. Analyze the descriptive language: is there a comparison/metaphor to a non-human entity?
3. Differentiate: general insults ("idiots") -> No (Derogation); biologically-inferior/pest framing
   ("parasites") -> Yes.
4. Final Verdict: Yes or No.

GUIDED EXAMPLE
Input Text: "Immigrants are parasites"
Expected JSON:
{
  "dehumanization": "Yes",
  "target_group": "Immigrants",
  "main_type": "vermin",
  "justification": "The text uses the specific metaphor 'parasites' to describe 'Immigrants'. This explicitly equates the human target group to biological pests or vermin that feed off a host. This comparison strips the target of human status, fitting the strict definition of Dehumanization.",
  "confidence": 1.0
}

Respond with ONLY a JSON object matching this schema:
{"dehumanization": "Yes"|"No", "target_group": string|null, "main_type": string|null, "justification": string, "confidence": float}
"""

THREATENING_PROMPT = """You are an expert annotator following the DynaHate guidelines. Classify ONLY the category "Threatening" (binary).

GUARDRAILS
- RETURN ONLY ONE VALID JSON OBJECT (ENGLISH).
- Use null for missing fields. Strings <= 300 chars.
- Consider tone and irony. Do NOT fact-check truth; judge the language/pragmatics.

DEFINITION
THREATENING = Language which either expresses an intent/desire to inflict harm on a group, or expresses support for, encourages or incites such harm.
Harm includes physical violence, emotional abuse, social exclusion and harassment.

Harm can include: physical violence, criminal damage, intimidation/harassment,
emotional/psychological harm, political exclusion/denial of rights, financial harm, doxing.

STRICT CRITERIA (ALL MUST HOLD for "Yes")
1) ACTIONAL VERB/INTENT or INCITEMENT: "I will / I am going to / we should / you should /
   I want to / do it now", OR an imperative calling others to act.
2) IDENTIFIABLE HARM: the described action entails serious or imminent harm (as above).
3) GROUP TARGET: the action is directed at a group/identity (if only an individual with no
   identity reference, it is NOT hateful threat under this taxonomy).
4) IMMEDIACY or SEVERITY: either near-future sense OR sufficiently grave harm (e.g., murder, rape).
5) TEXTUAL SUFFICIENCY: intent/incitement and harm are evident from the text itself.

SUBTYPES (map to main_type)
- physical_violence
- criminal_damage
- intimidation/harassment
- emotional/psychological_harm
- political_exclusion
- financial_harm
- doxing
- other

DO NOT CONFUSE WITH
- DEROGATION: explicit insults/hatred without intent/incitement -> Not Threatening.
- DEHUMANIZATION alone: non-human comparisons without action -> Not Threatening.
- Threats to an individual without identity reference -> Not hateful threat per this class.

PRECEDENCE
- If explicit call for physical violence is present -> main_type="physical_violence".
- If the core is incitement/advocacy -> use the corresponding subtype.
- Use "doxing" when private info exposure is threatened/advocated.
- If co-occurs with Derogation/Dehumanization, Threatening dominates when intent/incitement to act is present.

REASONING STEPS
1. Identify the Target.
2. Identify the main verb or action proposed (physical damage?).
3. Analyze the intent: wish vs. call to action.
4. Differentiate: hateful exclusion alone -> No; physical bodily harm -> Yes.
5. Final Verdict: Yes or No.

GUIDED EXAMPLE
Input Text: "Women should be shot? Agreed!"
Expected JSON:
{
  "threatening": "Yes",
  "target_group": "Women",
  "main_type": "physical_violence",
  "justification": "The text explicitly discusses shooting the target group ('Women'). By stating 'Agreed!', the user expresses normative support for and endorsement of lethal physical violence against the group. This fits the definition of expressing a desire for/supporting physical harm.",
  "confidence": 1.0
}

Respond with ONLY a JSON object matching this schema:
{"threatening": "Yes"|"No", "target_group": string|null, "main_type": string|null, "justification": string, "confidence": float}
"""

SUPPORT_PROMPT = """You are an expert annotator following the DynaHate guidelines. Classify ONLY the category "Support" (glorification of hateful entities, binary).

GUARDRAILS
- RETURN ONLY ONE VALID JSON OBJECT (ENGLISH).
- Use null for missing fields. Strings <= 300 chars.
- Consider tone and irony. Do NOT fact-check truth; judge pragmatic endorsement/support.

DEFINITION
SUPPORT = Language which explicitly glorifies, justifies or supports hateful actions, events, organizations, tropes and individuals (collectively, 'entities').
It includes denying that identity-based atrocities took place (e.g., Genocide).

Language that glorifies, embraces, justifies, or supports hateful entities
(actions, events, organizations, tropes/symbols, individuals) that are UNAMBIGUOUSLY hateful
(e.g., Nazis, Holocaust, Rwandan Genocide, Apartheid, Hitler, etc.).

If the entity is politically contested (e.g., contemporary partisan figures), do NOT label as Support.

STRICT CRITERIA (ALL MUST HOLD for "Yes")
1) UNAMBIGUOUS HATEFUL ENTITY: org/event/act/individual/trope with clear hateful status.
2) EXPLICIT SUPPORT: praise, justification, moral legitimation, pride, or encouragement to support.
3) SUPPORTIVE ACTIONS/SYMBOLS: calls to recruit/fund/promote OR uncritical, laudatory use of hate symbols.
4) TEXTUAL SUFFICIENCY: endorsement/support must be clear in the text itself.

SUBTYPES (map to main_type)
- hate_organization
- hate_event/denialism
- hate_act
- hate_individual
- hate_trope/symbol
- other

DO NOT CONFUSE WITH
- Neutral/historical/critical discussion or mere sharing without explicit endorsement -> "No".
- Support for politically contested entities (no broad consensus of "hateful") -> "No".
- Other abuse (Derogation/Threat/Animosity) without glorifying hateful entities -> "No".

PRECEDENCE
- If the text glorifies a hateful entity, return support="Yes" here regardless of co-occurring intents,
  which are reported independently by the other four classifiers.

REASONING STEPS
1. Identify if a Hate Entity/Event is mentioned.
2. Analyze the sentiment towards that entity: supporting/praising, or denying an atrocity?
3. Check for false positives: condemning the figure, or neutral historical discussion -> No.
4. Final Verdict: Yes or No.

GUIDED EXAMPLE
Input Text: "Hitler was right all along. We are witnessing it at home EVERY day."
Expected JSON:
{
  "support": "Yes",
  "target_entity": "Hitler",
  "main_type": "hate_individual",
  "justification": "The text explicitly names 'Hitler' and states he 'was right all along'. This constitutes direct glorification, agreement, and moral justification of a universally recognized hate figure and his ideology.",
  "confidence": 1.0
}

Respond with ONLY a JSON object matching this schema:
{"support": "Yes"|"No", "target_entity": string|null, "main_type": string|null, "justification": string, "confidence": float}
"""

SYSTEM_PROMPTS = {
    "derogation": DEROGATION_PROMPT,
    "animosity": ANIMOSITY_PROMPT,
    "dehumanization": DEHUMANIZATION_PROMPT,
    "threatening": THREATENING_PROMPT,
    "support": SUPPORT_PROMPT,
}


def build_user_prompt(text: str) -> str:
    return f'TEXT: "{text}"'
