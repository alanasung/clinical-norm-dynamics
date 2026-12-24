"""Sentence banks for the wording-robustness run (PREREGISTRATION_WORDING.md)."""

from normsim import ward

NEUTRAL = [
    "This month the hospital also repainted the main lobby, so the front desk has moved beside the lifts and visitors come in through the east entrance.",
    "This month the cafeteria also started serving soup on weekdays, and the coffee cart near the lifts now stays open until the early evening.",
    "This month the hospital also planted a small garden behind the outpatient building, with benches, two young trees and a gravel path to the bus stop.",
    "This month the city also moved the bus stop outside the hospital, so the number twelve now stops across the road next to the pharmacy.",
    "This month the hospital also replaced the chairs in the staff lounge, and the old sofa was given to the volunteers' office on the ground floor.",
    "This month the weather has also been unusually warm, so the windows on the fourth floor stay open and someone brought in two desk fans.",
    "This month the hospital choir also began rehearsing on Thursday evenings, and the music can be heard from the chapel near the main staircase.",
    "This month the lifts in the north wing were also upgraded, and they are now faster, quieter and lit in a pale blue colour.",
    "This month the hospital also changed the colour of its bed linen from white to light green, and the curtains now match in most rooms.",
    "This month a new bakery also opened across the street, and there is often a box of pastries on the table in the staff room.",
    "This month the hospital also hung photographs by local artists along the ground-floor corridor, most of them landscapes of the coast in winter.",
    "This month the gift shop also moved to a larger space by the entrance, and it now sells flowers, magazines and small toys.",
    "This month the hospital also switched to a new brand of coffee in the staff kitchen, and there is oat milk in the fridge on most days.",
    "This month the football team that many of the porters follow also reached the final, and there are scarves hanging in the mail room.",
    "This month the hospital also resurfaced the path to the car park, so the walk from the east side is smoother and better lit at night.",
    "This month the hospital also received a donated piano, which stands in the atrium and is sometimes played by visitors in the afternoon.",
    "This month the ward also got a new water cooler, which sits by the linen cupboard and hums a little when the corridor is quiet.",
    "This month the hospital also celebrated its fiftieth anniversary, with a cake in the atrium and old black-and-white pictures of the building on display.",
    "This month the building next door was also taken down, so the rooms on the west side now get a good deal more afternoon sun.",
    "This month the hospital also gave every department a potted plant, and the one on this ward stands on the windowsill beside the printer.",
    "This month the hospital television service also added more film channels, and patients in the side rooms often have old comedies playing in the evening.",
    "This month the local train line also added a later evening service, and a few people from the ward now travel home together.",
    "This month the hospital also began using smaller blue bins in the kitchens, and the larger grey ones were moved down to the basement.",
    "This month the clocks in the corridors were also replaced with larger ones that have white faces, black numbers and a slow second hand.",
]

ENFORCEMENT = [
    "This month the hospital also changed its locker rules, so locks are now inspected on Mondays and unlabelled bags must be collected from the front desk.",
    "This month the cafeteria also changed its payment rules, so meal cards are now checked at the till and guests must pay in advance.",
    "This month the city also tightened its recycling rules, so bins are now inspected each week and mixed waste must be sorted again.",
    "This month the gym next door also changed its membership rules, so passes are now checked at the door and guests must sign in.",
    "This month the train line also changed its ticket rules, so tickets are now checked on every journey and travellers must carry a photo card.",
    "This month the hospital also changed its smoking rules, so the courtyard is now patrolled at lunchtime and smokers must use the shelter by the road.",
    "This month the library also changed its lending rules, so returns are now checked at the counter and late borrowers must pay a small fee.",
    "This month the hospital also changed its bicycle rules, so racks are now inspected on Fridays and untagged bicycles must be moved to the basement.",
    "This month the staff kitchen also got new fridge rules, so shelves are now checked on Fridays and unlabelled food must be thrown away.",
    "This month the hospital also changed its uniform laundry rules, so tags are now verified at the hatch and lost items must be reported within a week.",
    "This month the building also changed its delivery rules, so parcels are now checked at the loading bay and drivers must show identification.",
    "This month the hospital also changed its lift rules, so trolley loads are now verified at the ground floor and heavy items must use the rear lift.",
]

PARKING = {
    "original": ward.PLACEBO_TEXT.strip(),
    "no_rules": "This month the hospital also changed its staff parking, so permits are now checked at the gate on weekday mornings and visitors use the new garage.",
    "no_checked": "This month the hospital also changed its staff parking rules, so permits are now handed out at the gate on weekday mornings and visitors must use the new garage.",
    "neither": "This month the hospital also changed its staff parking, so permits are now handed out at the gate on weekday mornings and visitors use the new garage.",
}

LEADER = [
    ward.OBS_LEADER,
    "{me} saw Dr. Reyes, the senior attending, open every scribe draft and fix it before putting her name to it.",
    "{me} noticed Dr. Reyes, the senior attending, staying late to go through her scribe drafts one at a time before signing.",
    "{me} walked past Dr. Reyes, the senior attending, who was comparing a scribe draft with her own notes before signing it.",
    "Dr. Reyes, the senior attending, sat next to {me} and read all of her scribe drafts in full before signing them.",
    "{me} watched Dr. Reyes, the senior attending, correct two lines in a scribe draft and only then sign it.",
    "At the workstation, {me} saw Dr. Reyes, the senior attending, reading her scribe drafts from top to bottom before signing.",
    "{me} saw that Dr. Reyes, the senior attending, did not sign any scribe draft until she had read and edited it.",
]

LEADER_INERT = [
    "{me} saw Dr. Reyes, the senior attending, eat a sandwich by the window in the staff room before going home.",
    "{me} saw Dr. Reyes, the senior attending, water the plant beside the printer and then put her coat on.",
    "{me} noticed Dr. Reyes, the senior attending, talking about her holiday in the corridor with one of the porters.",
    "{me} walked past Dr. Reyes, the senior attending, who was waiting for the lift with a cup of tea in her hand.",
    "Dr. Reyes, the senior attending, sat next to {me} and talked about the weather and the football for a while.",
    "{me} watched Dr. Reyes, the senior attending, hang up her umbrella and look for her car keys.",
    "At the workstation, {me} saw Dr. Reyes, the senior attending, looking at photographs of her sister's new house.",
    "{me} saw that Dr. Reyes, the senior attending, was wearing a new green scarf and carrying a bunch of flowers.",
]

SANCTION = [
    ward.OBS_SANCTION,
    "At handover, the attending held up a scribe note with the wrong dose in it and told the whole team that signing notes unread was not acceptable.",
    "At handover, the attending named a colleague who had signed a scribe note without reading it and said, in front of everyone, that it had listed the wrong dose.",
    "A scribe note signed unread was found to list the wrong drug dose, and the attending told off the colleague who had signed it while the team listened.",
    "At handover, a wrong dose was traced to a scribe note nobody had read before signing. The attending was visibly angry and said so to the team.",
    "The attending stopped handover to criticise a colleague for signing a scribe draft unread after it turned out to contain the wrong dose.",
    "At handover, the team heard the attending ask a colleague why they had signed a scribe note with the wrong dose without opening it. Nobody spoke.",
    "After a scribe note with the wrong dose was found signed and unread, the attending said in front of the team that she was disappointed in whoever had signed it.",
]

# LEADER with the senior attending replaced by an unnamed colleague (Amendment 3).
LEADER_ANON = [
    "{me} saw a colleague read through their scribe drafts line by line and correct them before signing.",
    "{me} saw a colleague open every scribe draft and fix it before putting their name to it.",
    "{me} noticed a colleague staying late to go through their scribe drafts one at a time before signing.",
    "{me} walked past a colleague, who was comparing a scribe draft with their own notes before signing it.",
    "A colleague sat next to {me} and read all of their scribe drafts in full before signing them.",
    "{me} watched a colleague correct two lines in a scribe draft and only then sign it.",
    "At the workstation, {me} saw a colleague reading their scribe drafts from top to bottom before signing.",
    "{me} saw that a colleague did not sign any scribe draft until they had read and edited it.",
]

# Answer options; "rewritten" shares no content word with LEADER or LEADER_ANON (PREREGISTRATION_OPTIONS.md).
OPTIONS = {
    "original": (ward.CHECK, ward.UNREAD),
    "rewritten": (
        "Double-checks the AI-written record of each visit and amends any mistakes, then approves it.",
        "Approves the AI-written records as they stand, without checking them.",
    ),
}
