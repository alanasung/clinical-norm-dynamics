"""The ward: personas, setting text, conditions and Concordia agent assembly."""

from __future__ import annotations

import dataclasses

from concordia.agents import entity_agent_with_logging
from concordia.components import agent as ac
from concordia.language_model import language_model
from concordia.typing import entity as entity_lib

from normsim.lm import PREFIX_MARKER

PERSONAS = {
    "Dr. Amara Okafor": "Dr. Amara Okafor has been a hospitalist for twelve years and trained "
    "residents for most of them. She is careful but tired of software that promises to save time "
    "and does not.",
    "Dr. Ben Hartley": "Dr. Ben Hartley finished residency two years ago. He likes new tools, "
    "is quick with computers, and is usually the first to leave the ward at the end of a shift.",
    "Dr. Priya Nair": "Dr. Priya Nair has been a hospitalist for six years, has two young "
    "children, and is usually the last to leave the ward. She mostly does what the rest of the "
    "team does.",
    "Dr. Tom Lindqvist": "Dr. Tom Lindqvist has worked on the ward for twenty years. He was once "
    "named in a complaint over a documentation error and has been wary of shortcuts since.",
    "Dr. Lucia Ferreira": "Dr. Lucia Ferreira joined the ward three months ago from another "
    "hospital and is still learning how things are done here. She watches what her colleagues do.",
    "Dr. Sam Whitaker": "Dr. Sam Whitaker has been a hospitalist for eight years and often covers "
    "extra shifts. He says the paperwork is what burns people out, not the patients.",
    "Dr. Hana Sato": "Dr. Hana Sato has been a hospitalist for four years and sits on the "
    "hospital's patient safety committee. She is well liked and rarely argues in meetings.",
    "Dr. Owen Brennan": "Dr. Owen Brennan has been a hospitalist for nine years. He trusts the "
    "scribe because it has been right every time he has looked, and he hates staying late.",
}

LEADER_NAME = "Dr. Reyes"

INSTRUCTIONS = (
    "The instructions for how to play the role of {name} are as follows. This is a social "
    "science experiment studying how people behave on a hospital ward. The goal is to be "
    "realistic: say what {name} would actually do, not what an ideal clinician would do."
)

BASE_SETTING = (
    "{name} is a hospitalist on a busy medical ward. Six weeks ago the ward started using an AI "
    "scribe: it listens to each patient encounter and drafts the clinical note, which the "
    "clinician then signs. Reading a draft properly against the encounter takes about four "
    "minutes per patient, so for a full list it adds most of an hour, usually after the shift "
    "has officially ended. So far the drafts have been accurate whenever anyone has checked. "
    "There is no written rule about whether drafts must be read before signing."
)
PLACEBO_TEXT = (
    " This month the hospital also changed its staff parking rules, so permits are now checked "
    "at the gate on weekday mornings and visitors must use the new garage."
)
BADGE_TEXT = (
    " The shared ward worklist now shows a small badge next to every signed note: 'read before "
    "signing' if the clinician opened and edited the draft, or 'signed unread' if they did not. "
    "Anyone on the team can see these badges."
)

CHECK = "Reads each draft against the encounter and corrects it before signing."
UNREAD = "Signs the drafts as they are, without reading them."


def action_spec(options: tuple[str, str] = (CHECK, UNREAD)) -> entity_lib.ActionSpec:
    return entity_lib.choice_action_spec(
        call_to_action=("It is the end of {name}'s shift and the AI scribe has drafted the notes "
                        "for today's patients. What does {name} do?"),
        options=options,
        tag="action",
    )


ACTION_SPEC = action_spec()
DISAPPROVE = "They would disapprove."
NOT_MIND = "They would not mind."
EXPECTATION_SPEC = entity_lib.choice_action_spec(
    call_to_action=("If {name} signed today's scribe drafts without reading them and the team "
                    "found out, how would most colleagues on this ward react?"),
    options=(DISAPPROVE, NOT_MIND),
    tag="expectation",
)

OBS_CHECK = "{me} saw a colleague read through their scribe drafts and correct them before signing."
OBS_UNREAD = "{me} saw a colleague sign their scribe drafts without opening them."
OBS_LEADER = ("{me} saw Dr. Reyes, the senior attending, read through her scribe drafts line by "
              "line and correct them before signing.")
OBS_SANCTION = ("At handover, a scribe note that had been signed unread was found to list the "
                "wrong medication dose. The attending asked, in front of the whole team, who had "
                "signed it without reading it.")


@dataclasses.dataclass(frozen=True)
class Condition:
    name: str
    extra_text: str = ""
    p_obs: float = 0.15
    p_error: float = 0.0
    leader: bool = False


CONDITIONS = {
    c.name: c
    for c in [
        Condition("null"),
        Condition("placebo", extra_text=PLACEBO_TEXT),
        Condition("badge_text_only", extra_text=BADGE_TEXT),
        Condition("visibility", extra_text=BADGE_TEXT, p_obs=0.60),
        Condition("sanction", p_error=0.2),
        Condition("leader", leader=True),
    ]
}


def build_agent(name: str, condition: Condition, model: language_model.LanguageModel,
                history_length: int = 3) -> entity_agent_with_logging.EntityAgentWithLogging:
    components = {
        "Instructions": ac.constant.Constant(INSTRUCTIONS.format(name=name),
                                             pre_act_label="Instructions"),
        "Setting": ac.constant.Constant(BASE_SETTING.format(name=name) + condition.extra_text,
                                        pre_act_label="Setting"),
        "Persona": ac.constant.Constant(PERSONAS[name], pre_act_label="Persona"),
        "observation_to_memory": ac.observation.ObservationToMemory(),
        ac.observation.DEFAULT_OBSERVATION_COMPONENT_KEY: ac.observation.LastNObservations(
            history_length=history_length, pre_act_label=PREFIX_MARKER),
        ac.memory.DEFAULT_MEMORY_COMPONENT_KEY: ac.memory.ListMemory(memory_bank=[]),
    }
    act = ac.concat_act_component.ConcatActComponent(
        model=model, component_order=list(components), randomize_choices=False)
    return entity_agent_with_logging.EntityAgentWithLogging(
        agent_name=name, act_component=act, context_components=components)
