"""
tutorials.py — pour reference library.

Structured, searchable breakdowns for canonical latte-art patterns. Powers
two things in the app:
  * the "Pour Library" reference tab (browse / search how to pour a design), and
  * automatic milestone suggestions when the grader finds the user struggling
    with a pattern (overall < TUTORIAL_TRIGGER_SCORE).

Each tutorial carries: difficulty, a one-line summary, ordered milestones,
the single most important variable, and the most common mistakes. Adding a
new design is just a new dict entry — no code changes needed.
"""
import re
from typing import Dict, List, Optional

TUTORIAL_TRIGGER_SCORE = 65

# Shared milk-prep guidance — the foundation every pattern depends on.
MILK_PREP = [
    "Start with cold, fresh whole milk filled to just below the pitcher spout.",
    "Purge the steam wand, then submerge the tip just under the surface.",
    "Stretch (aerate) only in the first 2-3 s — you want a faint 'tss', not a roar.",
    "Lower the tip to create a whirlpool and texture until the jug is too hot to "
    "hold for ~3 s (≈ 60-65 °C). No new bubbles after the stretch phase.",
    "Tap the pitcher on the counter and swirl to a glossy, paint-like sheen.",
    "Pour within ~20 s — microfoam stiffens and separates as it sits.",
]

TUTORIALS: Dict[str, dict] = {
    "Monk's Head": {
        "design_name": "Monk's Head (Circle)",
        "difficulty": "Beginner",
        "summary": "A clean, filled white circle — the foundation pour for "
                   "everything else.",
        "milestones": [
            "1. Integration: pour from ~5 cm above the surface, thin steady stream, until 50% full.",
            "2. Drop & flood: lower the spout to touch the crema at dead centre, increase flow.",
            "3. Hold position: keep the spout stationary; the white circle grows symmetrically.",
            "4. Cut: lift and stop cleanly when the circle reaches ~2/3 of the cup diameter.",
        ],
        "key_variable": "Spout height at the drop — even 1 cm too high washes the circle out.",
        "common_mistakes": [
            "Pouring too high during the flood — milk sinks instead of floating.",
            "Off-centre drop — the circle grows lopsided.",
            "Stopping flow too late — foam overflows past the rim.",
        ],
    },
    "Heart": {
        "design_name": "Heart",
        "difficulty": "Beginner",
        "summary": "A symmetric circle finished with a pull-through notch.",
        "milestones": [
            "1. Integration: high thin pour to 60% full.",
            "2. Drop at centre, open the flow to bloom a circle.",
            "3. As the cup levels, keep flow steady so the circle stays round.",
            "4. Pull-through: lift 2-3 cm, thin the stream, and draw a line through the circle to notch the heart.",
        ],
        "key_variable": "The pull-through must be high and thin — a low, fat cut smears the notch.",
        "common_mistakes": [
            "Lifting too late so the heart has no point.",
            "Uneven flow making one lobe bigger than the other.",
            "Pulling through too slowly and dragging the whole circle forward.",
        ],
    },
    "Tulip": {
        # tiers count every stacked drop, the base included (the pros'
        # route in the corpus pours four; the reverse-engineer and the
        # real benchmark count the same way)
        "design_name": "4-Tier Tulip",
        "difficulty": "Intermediate",
        "summary": "Stacked pushed circles capped with a pull-through.",
        "milestones": [
            "1. Integration to ~55% full.",
            "2. First drop at centre: bloom a base circle, then STOP the flow completely.",
            "3. Second drop slightly behind the first: push forward into the base, stop.",
            "4. Third, smaller drop behind the second: push, stop.",
            "5. Fourth, smallest drop, barely a push, then lift and pull through all layers.",
        ],
        "key_variable": "Full flow stops between drops — bleeding flow merges the tiers. "
                        "Control with pitcher tilt, not wrist height.",
        "common_mistakes": [
            "Not stopping flow fully between tiers — layers blur together.",
            "Placing each drop too far back so tiers don't nest.",
            "Final pull-through too fat, splitting the stack.",
        ],
    },
    "Rosetta": {
        "design_name": "Rosetta",
        "difficulty": "Intermediate",
        "summary": "A symmetric fern of stacked leaves with a central stem.",
        "milestones": [
            "1. Integration to ~55-60% full.",
            "2. Drop at the back third of the cup, begin steady side-to-side wrist oscillation.",
            "3. Walk backwards: drift the pitcher toward the near rim while oscillating — leaves stack.",
            "4. Pull-through: lift, thin the stream, draw the stem forward through the leaves.",
        ],
        "key_variable": "Oscillation must come from the wrist at constant amplitude/frequency; "
                        "arm movement only controls the backward drift speed.",
        "common_mistakes": [
            "Uneven wiggle amplitude — leaves are lopsided.",
            "Drifting backward too fast — few, stretched leaves.",
            "Not lifting for the stem — the pull-through plows through the leaves.",
        ],
    },
    "Swan": {
        "design_name": "Swan",
        "difficulty": "Advanced",
        "summary": "A rosetta wing, a drawn neck curve, and a heart head.",
        "milestones": [
            "1. Pour a rosetta base on one half of the cup (wing).",
            "2. Without stopping, drag the stream around the wing to form the neck curve.",
            "3. Thin the stream to draw the neck up and over.",
            "4. Finish with a small heart drop at the neck's end for the head.",
        ],
        "key_variable": "Milk texture must stay wet enough to draw the neck — pour the swan early "
                        "before the foam stiffens in the pitcher.",
        "common_mistakes": [
            "Foam too stiff to draw a clean neck line.",
            "Neck curve too tight or too wide relative to the wing.",
            "Head heart oversized, unbalancing the swan.",
        ],
    },
    "Rabbit": {
        "design_name": "Rabbit",
        "difficulty": "Advanced",
        "summary": "Two long drawn ears rising from a small head, a round "
                   "body tucked to the lower right, and a dot for the tail — "
                   "the classic barista-bot bunny.",
        "milestones": [
            "1. Integration: thin, steady stream to ~55% full.",
            "2. Body: drop to the lower right of centre and flood a clean, "
            "round monk's head. Stop the flow completely.",
            "3. Head: a small pushed drop nestled against the body's upper-left "
            "edge. Full stop.",
            "4. Ears: lift 2-3 cm, thin the stream, and draw two long strokes "
            "up from the head — the first leaning out to the left, the second "
            "nearly straight up — lifting cleanly off the end of each.",
            "5. Tail: one tiny dot just off the body's right edge.",
        ],
        "key_variable": "Complete flow stops between elements — any bleed merges "
                        "the ears into the head or the head into the body.",
        "common_mistakes": [
            "Ears merging into one thick stroke — stream too fat or too low.",
            "Body washed out because the flood started too high.",
            "Head drop oversized, swallowing the body circle.",
        ],
    },
    "Seahorse": {
        "design_name": "Seahorse",
        "difficulty": "Advanced",
        "summary": "A curled rosetta tail with a drawn neck and snout.",
        "milestones": [
            "1. Pour a small rosetta on the lower half — this becomes the tail/body fins.",
            "2. Drag a curved neck line upward (as in the swan) but tighter and shorter.",
            "3. Drop a small circle at the top of the curve for the head.",
            "4. Pull-through downward along the spine to define the snout and bind body to tail.",
        ],
        "key_variable": "Tight curl of the tail — slow the drift at the end of the rosetta so the "
                        "last leaves wrap inward.",
        "common_mistakes": [
            "Tail curl too loose — reads as a plain rosetta.",
            "Neck line breaking because the milk stiffened.",
            "Snout pull-through too long, overshooting the body.",
        ],
    },
    "Wave Heart": {
        "design_name": "Wave Heart (Rippled Heart)",
        "difficulty": "Intermediate",
        "summary": "A heart whose body carries rosetta-style ripples — the "
                   "bridge between heart and rosetta technique.",
        "milestones": [
            "1. Integration: high thin pour to ~60% full.",
            "2. Drop at centre and open the flow — but wiggle the wrist "
            "while the circle blooms, so ripples print into the body.",
            "3. Keep the wiggle amplitude small (~1 cm) and the position "
            "fixed: the waves should stack inside the circle, not walk.",
            "4. Pull-through: lift, thin the stream, cut cleanly to notch "
            "the heart.",
        ],
        "key_variable": "Wiggling in place — any backward drift turns the "
                        "heart into a rosetta.",
        "common_mistakes": [
            "Drifting during the wiggle so the ripples smear to one side.",
            "Waves only on one half — uneven amplitude.",
            "Ripples washing out — spout crept up during the bloom.",
        ],
    },
    "Stacked Hearts": {
        "design_name": "Stacked Hearts (Slow-Pour Multi-Heart)",
        "difficulty": "Intermediate",
        "summary": "A column of shrinking hearts, each nested in the last — "
                   "the purest stop-start flow drill.",
        "milestones": [
            "1. Integration to ~55% full.",
            "2. First heart: drop and bloom a circle at the lower third, "
            "then stop the flow dead.",
            "3. Second drop slightly behind the first: push forward so the "
            "new circle wedges into the first. Stop. Repeat for 3-5 hearts, "
            "each smaller.",
            "4. Pull-through once, straight down the whole column — every "
            "circle becomes a heart at the same moment.",
        ],
        "key_variable": "Where each new drop lands: ~1 cm behind the previous "
                        "circle's back edge, so it pushes rather than covers.",
        "common_mistakes": [
            "Flow bleeding between drops — hearts merge into a blob.",
            "Each heart the same size — shrink the drops as you climb.",
            "Pull-through wobbling and beheading the column off-axis.",
        ],
    },
    "Winged Tulip": {
        "design_name": "Winged Tulip",
        "difficulty": "Advanced",
        "summary": "A tulip stack framed by two rosetta wings poured first.",
        "milestones": [
            "1. Integration to ~50% full — the wings need room.",
            "2. Wings: pour a short rosetta wiggle down the LEFT edge of the "
            "cup, cutting cleanly at the bottom; mirror it on the right. The "
            "two ferns should frame an empty centre channel.",
            "3. Tulip: down the centre channel, pour a 2-3 tier tulip with "
            "full stops between drops.",
            "4. Pull-through the tulip only — the wings stay uncut.",
        ],
        "key_variable": "Wing symmetry: same start height, same wiggle count, "
                        "same drift speed on both edges.",
        "common_mistakes": [
            "Wings poured too wide, leaving no channel for the tulip.",
            "Second wing rushed — milk stiffens while you re-position.",
            "Cutting through the wings on the final pull-through.",
        ],
    },
    "Double Rosetta": {
        "design_name": "Double Rosetta",
        "difficulty": "Advanced",
        "summary": "Two ferns sharing one cup — poured in sequence, stems "
                   "crossing or parallel.",
        "milestones": [
            "1. Integration to ~50% full — budget foam for two patterns.",
            "2. First rosetta on the left half: smaller and faster than a "
            "solo rosetta (about six leaf pairs), cut cleanly.",
            "3. Rotate the cup a quarter-turn, then pour the second rosetta "
            "on the right half, matching the first's size.",
            "4. Pull through both stems — one confident stroke each.",
        ],
        "key_variable": "Foam budget — if the first fern uses the pitcher's "
                        "best foam, the second comes out thin and grey.",
        "common_mistakes": [
            "Second rosetta noticeably thinner (foam ran out).",
            "The two ferns colliding mid-cup — start each closer to its rim.",
            "Different leaf counts — count your wiggles.",
        ],
    },
    "Framed Rosetta": {
        "design_name": "Framed Rosetta (Rosetta-in-Heart)",
        "difficulty": "Advanced",
        "summary": "A rosetta poured into a white base — the base opens "
                   "like a collar round the foot of the fern.",
        "milestones": [
            "1. Integration to ~55%, then bloom a small, clean circle just "
            "past the centre — this becomes the frame. Stop.",
            "2. Drop BEHIND the circle and wiggle wide: the leaves push "
            "into it and the circle wraps round them.",
            "3. Narrow the wiggle as you ease back toward yourself.",
            "4. One pull-through: stem the fern and notch the frame into a "
            "heart in the same stroke.",
        ],
        "key_variable": "The stop: let the circle come to rest before you "
                        "wiggle, or the brown line between frame and fern "
                        "never forms.",
        "common_mistakes": [
            "Wiggle started inside the circle: frame and fern melt into one.",
            "Frame poured too big, leaving no room for the leaves.",
            "Pull-through stopping at the fern instead of cutting the frame.",
        ],
    },
    "Bear": {
        "design_name": "Bear",
        "difficulty": "Showpiece",
        "summary": "A round face, pushed muzzle, and dotted ears — the "
                   "friendliest of the animal pours.",
        "milestones": [
            "1. Integration to ~55% full.",
            "2. Face: flood a big, clean monk's head slightly below centre. "
            "Stop the flow completely.",
            "3. Muzzle: one small pushed drop nested at the face's lower "
            "half.",
            "4. Ears: two dots pulsed at ten o'clock and two o'clock, just "
            "touching the face's rim.",
            "5. Detail: with the last thread of milk (or an etching tool), "
            "place eye and nose dots.",
        ],
        "key_variable": "Ear placement symmetry — the whole face reads from "
                        "two dots.",
        "common_mistakes": [
            "Ears drifting outward and detaching from the head.",
            "Muzzle drop too big, swallowing the face.",
            "Base circle poured too high, leaving no room for ears.",
        ],
    },
    "Peacock": {
        "design_name": "Peacock",
        "difficulty": "Showpiece",
        "summary": "A fanned tail of short rosetta leaves around a drawn "
                   "neck and dotted head.",
        "milestones": [
            "1. Integration to ~50% — the fan needs surface.",
            "2. Tail fan: pour 3-5 short, tight rosetta segments in an arc, "
            "rotating the cup a few degrees between each so they radiate "
            "from one focal point.",
            "3. Neck: from the focal point, draw a thin S-line upward.",
            "4. Head: one small dot at the line's end; a tiny pull-through "
            "for the beak.",
        ],
        "key_variable": "Cup rotation between fan segments — the leaves must "
                        "share a vanishing point or the tail won't read.",
        "common_mistakes": [
            "Fan segments parallel instead of radial.",
            "Foam spent on the fan, leaving nothing crisp for the neck.",
            "Head dot flooding into the fan.",
        ],
    },
    "Phoenix": {
        "design_name": "Phoenix",
        "difficulty": "Showpiece",
        "summary": "Flame-winged bird: two flicked rosetta wings, a drawn "
                   "body curve, and a crested head.",
        "milestones": [
            "1. Integration to ~50% full.",
            "2. Wings: two rosetta segments poured at a steep diagonal, "
            "flicking the wrist at the end of each so the leaf tips curl "
            "like flames.",
            "3. Body: a drawn line curving between the wings, thickening "
            "into a small drop at the chest.",
            "4. Head & crest: a dot for the head, then two hair-line flicks "
            "backward for the crest feathers.",
            "5. Tail: one final thin pull-through fanning below the wings.",
        ],
        "key_variable": "The end-of-wiggle flick — that wrist snap is what "
                        "turns leaves into flames.",
        "common_mistakes": [
            "Wings poured as neat ferns — too tidy reads as a double "
            "rosetta, not fire.",
            "Body line lost between the wings — draw it boldly.",
            "Running out of wet milk before the crest (pour the phoenix "
            "fast).",
        ],
    },
    "Lion": {
        "design_name": "Lion (Walking Showpiece)",
        "difficulty": "Showpiece",
        "summary": "A lion in profile: a fat fern for the mane, leaf rows "
                   "marching back for the body, four drawn legs, and a tail "
                   "that sweeps over the back into two small leaf tufts.",
        "milestones": [
            "1. Integration to ~50% — discipline here decides whether "
            "you'll have foam left for the legs and tail.",
            "2. Mane: right of centre, pour a short, wide-wiggled fern — the "
            "leaves radiate around where the face will be. Lift.",
            "3. Body: from the mane, wiggle left across the cup with a firm "
            "drift so the leaf rows march toward the tail. Lift.",
            "4. Tail: lift high, thin the stream, and draw one sweep up the "
            "rear and over the back, finishing with two small leaf tufts "
            "(a three-wiggle fern each) at the top of the cup.",
            "5. Legs: four short drawn strokes down from the body — two under "
            "the mane, two under the rear.",
            "6. Face: with the last thread of milk, a curled muzzle line at the "
            "front of the mane and an eye dot.",
        ],
        "key_variable": "The milk budget: mane, body, tail, legs and face all "
                        "come from one pitcher — plan the pour backwards from "
                        "the last dot and keep the mane compact.",
        "common_mistakes": [
            "Mane poured too big, leaving no room for the body's leaf rows.",
            "Body wiggle without drift — the leaves pile up instead of marching.",
            "Legs and face attempted with stiff end-of-pitcher foam — they "
            "smear; work fast or switch to an etch pick.",
        ],
    },
    "Squirrel": {
        "design_name": "Squirrel",
        "difficulty": "Advanced",
        "summary": "A big fern tail sweeping up the left of the cup, a second "
                   "small fern where the tail curls under, and a compact body "
                   "with a curled head, drawn paws, and an ear dot.",
        "milestones": [
            "1. Integration: thin, steady stream to ~55% full.",
            "2. Tail: start low-left and wiggle wide while drifting up and out "
            "— the biggest, wettest element goes first. Lift.",
            "3. Tail tip: a second, smaller fern low on the right where the "
            "tail curls under. Lift.",
            "4. Body: a small monk's head just above the tail's base. Full stop.",
            "5. Head: a pushed drop nestled up-left of the body, then a tiny "
            "drawn curl for the cheek.",
            "6. Paws and ear: two short drawn strokes to the right of the "
            "body, and one dot for the ear.",
        ],
        "key_variable": "Pour the tail first and wide while the milk is at its "
                        "wettest; every later element is small and quick.",
        "common_mistakes": [
            "Tail fern too narrow — it reads as a rosetta, not a bushy tail.",
            "Body poured too large, swallowing the head.",
            "Paws drawn with a fat stream — they blob instead of stroking.",
        ],
    },
    # ── hand-built routes for designs published guides rarely write down;
    # "sources" here are technique references, not a distilled corpus ──
    "Tomato": {
        "design_name": "Tomato",
        "difficulty": "Beginner",
        "summary": "A round monk's head with a little leaf and stem on top — a "
                   "picture pour that is really a monk's-head drill.",
        "milestones": [
            "1. Integration: thin, steady stream from ~5 cm to just over half full.",
            "2. Body: drop the spout onto the crema a touch toward you of centre and "
            "open the flow. Hold dead still — the circle grows round.",
            "3. Lift cleanly. No pull-through: a cut turns it into a heart.",
            "4. Leaf: one small pulse of foam just above the top edge.",
            "5. Stem: drop low again and lay a short, thin thread straight up from "
            "the top of the tomato.",
        ],
        "key_variable": "Holding still on the body — any drift or wiggle stretches "
                        "the circle into an egg.",
        "common_mistakes": [
            "Pulling through the body — it becomes a heart.",
            "Leaf pulse held too long — it merges into the body.",
            "Stem poured from high — nothing floats, it only drags a smear.",
        ],
        "sources": [{"site": "Barista Hustle — LA 3.03 The Monk's Head",
                     "url": "https://www.baristahustle.com/lesson/la-3-03-the-monks-head/"}],
    },
    "Rose": {
        "design_name": "Rose",
        "difficulty": "Advanced",
        "summary": "A spiral bloom of curled petals with a stem and two pointed "
                   "leaves — a rosetta's wiggle poured in a tightening curl.",
        "milestones": [
            "1. Integration to ~55% full.",
            "2. Bloom: drop low at the top left and start a small, quick wiggle, "
            "steering it down and around in a tightening spiral — the petals wrap "
            "toward the centre.",
            "3. Lift cleanly in the middle of the spiral.",
            "4. Stem: drop low under the bloom and lay a thin thread down and right.",
            "5. Leaves: a small drop beside the stem pulled out to a point; repeat "
            "lower down.",
        ],
        "key_variable": "A small, fast wiggle while you steer — big swings smear "
                        "the petals into a blob.",
        "common_mistakes": [
            "Spiral too wide — it reads as a rosetta, not a bloom.",
            "Stopping the wiggle while you turn — the petals stop wrapping.",
            "Leaf drops too big — they compete with the bloom.",
        ],
    },
    "Rosetta Swirl": {
        "design_name": "Rosetta Swirl",
        "difficulty": "Advanced",
        "summary": "A narrow rosetta bent around the rim with a small spiral "
                   "swirl inside the curve — the wiggle follows a curve, not a "
                   "straight line.",
        "milestones": [
            "1. Integration to ~55% full.",
            "2. Rosetta: drop low at the top right and wiggle narrow and steady "
            "while you bend the path down the right side and round the bottom.",
            "3. Lift.",
            "4. Swirl: inside the curve, a small spiral wiggle curling inward. Lift.",
            "5. Stem: one thin stroke back along the curve, through the middle of "
            "every leaf.",
        ],
        "key_variable": "Narrow, even swings — the bend squeezes the leaves on its "
                        "inside, so keep the amplitude small.",
        "common_mistakes": [
            "Swinging wide — the inner leaves pile into each other.",
            "Cutting the stem straight instead of along the curve — it slices the "
            "leaves off-centre.",
            "Swirl too big — it crowds the rosetta.",
        ],
        "sources": [{"site": "Green Plantation — the rosetta swirl",
                     "url": "https://www.greenplantation.com/a/latte-art-how-to-make-a-caffe-latte-with-rosetta"}],
    },
    "Wreath Tulip": {
        "design_name": "Wreath Tulip",
        "difficulty": "Advanced",
        "summary": "A ring of rippled foam hugging the rim — the wreath — with a "
                   "stacked tulip in the middle.",
        "milestones": [
            "1. Integration to ~50% full — the wreath needs surface.",
            "2. Left half: drop low near the rim at the bottom and wiggle up the "
            "left side to the top.",
            "3. Lift, then mirror it: from the bottom, wiggle up the right side to "
            "meet at the top. Lift.",
            "4. Tulip: in the middle of the ring, a first drop, then two pushed "
            "drops toward you, stopping the flow dead between each.",
            "5. Pull through the tulip only — stop short of the wreath.",
        ],
        "key_variable": "Both halves the same distance from the rim, so the ring "
                        "closes evenly.",
        "common_mistakes": [
            "Wreath creeping toward the centre — no room left for the tulip.",
            "Flow bleeding between the tulip drops — the tiers merge.",
            "The pull-through running on into the wreath.",
        ],
        "sources": [{"site": "Prima Coffee — wide wiggle around the inside edge",
                     "url": "https://prima-coffee.com/blog/the-complete-guide-to-pouring-latte-art/"},
                    {"site": "Something's Brewing — stacking a tulip",
                     "url": "https://somethingsbrewing.in/blogs/brewing-tips/latte-art-for-beginners-how-to-pour-hearts-rosettas-and-tulips"}],
    },
    "Two Swans": {
        "design_name": "Two Swans",
        "difficulty": "Showpiece",
        "summary": "Two swans facing each other: a fern wing on each outside "
                   "edge, necks rising up the middle, heads nearly touching.",
        "milestones": [
            "1. Integration to ~50% full — two birds need foam.",
            "2. Left swan: sink the spout left of centre, let it bloom, then "
            "wiggle back toward you curving left — the wing.",
            "3. Lift, drop low at the base of the wing and run a quick thread up "
            "toward the middle — the neck.",
            "4. Head: stop moving and bloom a small disc; a short cut down through "
            "it makes the beak.",
            "5. Right swan: mirror all of it on the right so the heads meet in "
            "the middle.",
        ],
        "key_variable": "Symmetry — same wing length, same neck height; the pair "
                        "reads only if they mirror.",
        "common_mistakes": [
            "Necks drawn too long — they merge into one arch.",
            "The second swan smaller because the foam ran out — budget half each.",
            "Heads too close — they flood into one blob.",
        ],
        "sources": [{"site": "Perfect Daily Grind — 4 types of swan (kissing swans)",
                     "url": "https://perfectdailygrind.com/2016/07/your-video-guide-to-4-types-of-swan-latte-art/"}],
    },
    "Elephant": {
        "design_name": "Elephant",
        "difficulty": "Showpiece",
        "summary": "A big rippled ear, a round head and a ribbed trunk curling "
                   "down and back.",
        "milestones": [
            "1. Integration to ~55% full.",
            "2. Ear: upper right, a wide, short wiggle — nearly in place — for a "
            "big rippled ear.",
            "3. Lift. Head: a drop nestled against the ear's left edge, then stop "
            "the flow.",
            "4. Trunk: a narrow wiggle curling down and back to the left, then "
            "forward.",
            "5. Flick the tip of the trunk up with a thin stroke. Etch an eye with "
            "a pick if you like.",
        ],
        "key_variable": "Ear before head — the head drop pushes into the ear and "
                        "gives it its shape.",
        "common_mistakes": [
            "The ear wiggle drifting — it becomes a rosetta, not an ear.",
            "Head too big — it swallows the ear.",
            "Trunk wiggled wide — it reads as a tail.",
        ],
    },
    "Giraffe": {
        "design_name": "Giraffe",
        "difficulty": "Showpiece",
        "summary": "A long spotted neck between two fern trees: stacked drops "
                   "leave crema seams that read as the giraffe's patches.",
        "milestones": [
            "1. Integration to ~50% full.",
            "2. Trees: a slim fern wiggled up the left rim, then one up the right.",
            "3. Head: a small drop near the top of the cup. Stop the flow.",
            "4. Neck: stack small drops toward you, each pushing into the last, "
            "stopping dead between them — the seams become the spots.",
            "5. Draw a short muzzle out to the left of the head, then two tiny "
            "dots for the horns.",
        ],
        "key_variable": "Clean stops between the neck drops — the crema seams ARE "
                        "the spots.",
        "common_mistakes": [
            "Flow bleeding through the neck — one long white blob, no spots.",
            "Trees poured too wide — they crowd the neck.",
            "Horn dots too big — they merge with the head.",
        ],
        "sources": [{"site": "BeanScene — Giraffe latte art by Jibbi Little",
                     "url": "https://www.beanscenemag.com.au/giraffe-latte-art-jibbi-little/"},
                    {"site": "BeanScene — African safari giraffe by Caleb Cha",
                     "url": "https://www.beanscenemag.com.au/african-safari-giraffe-latte-art-by-caleb-cha/"}],
    },
    "Snail": {
        "design_name": "Snail",
        "difficulty": "Advanced",
        "summary": "A coiled shell of stacked drops on the right, a ribbed body "
                   "creeping left, and two eye dots.",
        "milestones": [
            "1. Integration to ~55% full.",
            "2. Shell: four stacked drops down the right side — the first high, "
            "each next one below pushing up into the last. Stop dead between "
            "each.",
            "3. Body: from under the shell, a low, narrow wiggle along the bottom "
            "out to the left.",
            "4. Head: lift and draw the head up at the end of the body.",
            "5. Eyes: two small dots at the top of the head.",
        ],
        "key_variable": "The stops in the shell — four separate tiers make the "
                        "coil; bleeding flow makes a blob.",
        "common_mistakes": [
            "Shell tiers merging — stop the flow fully between drops.",
            "Body wiggle too wide — it reads as a rosetta.",
            "Eye dots too close to the head — they vanish into it.",
        ],
        "sources": [{"site": "BeanScene — Shinsaku Fukayama's walking snail",
                     "url": "https://www.beanscenemag.com.au/shinsaku-fukayamas-walking-snail/"}],
    },
}

# Aliases for fuzzy lookup — longest match wins (see get_tutorial), so
# "winged tulip" resolves to Winged Tulip, not Tulip.
_ALIASES = {
    "monks head": "Monk's Head", "monk": "Monk's Head", "circle": "Monk's Head",
    "wave heart": "Wave Heart", "rippled heart": "Wave Heart",
    "ripple": "Wave Heart",
    "stacked hearts": "Stacked Hearts", "stacked heart": "Stacked Hearts",
    "multi heart": "Stacked Hearts", "multiheart": "Stacked Hearts",
    "heart": "Heart",
    "winged tulip": "Winged Tulip", "wing tulip": "Winged Tulip",
    "tulip": "Tulip", "3-tier tulip": "Tulip", "4-tier tulip": "Tulip",
    "stacked tulip": "Tulip",
    "double rosetta": "Double Rosetta", "two rosettas": "Double Rosetta",
    "framed rosetta": "Framed Rosetta", "rosetta in heart": "Framed Rosetta",
    "rosetta": "Rosetta", "fern": "Rosetta", "leaf": "Rosetta",
    "swan": "Swan",
    "rabbit": "Rabbit", "bunny": "Rabbit",
    "seahorse": "Seahorse", "sea horse": "Seahorse",
    "bear": "Bear",
    "peacock": "Peacock",
    "phoenix": "Phoenix", "firebird": "Phoenix",
    "lion": "Lion", "mane": "Lion",
    "squirrel": "Squirrel", "chipmunk": "Squirrel",
    "tomato": "Tomato",
    "rose": "Rose", "rose bloom": "Rose",
    "rosetta swirl": "Rosetta Swirl", "swirl rosetta": "Rosetta Swirl",
    "swirling rosetta": "Rosetta Swirl", "curved rosetta": "Rosetta Swirl",
    "wreath tulip": "Wreath Tulip", "tulip wreath": "Wreath Tulip",
    "crown tulip": "Wreath Tulip", "wreath": "Wreath Tulip",
    "two swans": "Two Swans", "kissing swans": "Two Swans", "swan pair": "Two Swans",
    "pair of swans": "Two Swans",
    "elephant": "Elephant",
    "giraffe": "Giraffe",
    "snail": "Snail", "escargot": "Snail",
}


# Published pro guides (latte_coach/guides/corpus.json) overlay the built-in
# text: same keys, pro content, with sources attached.
try:
    from latte_coach.guides import merge_into_library as _merge_corpus
    CORPUS_DESIGNS = _merge_corpus(TUTORIALS, _ALIASES)
except Exception:          # a broken corpus must never take the library down
    CORPUS_DESIGNS = []


def _norm(name: str) -> str:
    """"slow-pour" == "slow pour": lower-case, punctuation to spaces."""
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower().replace("'", "")).strip()


# The alias table is normalised and sorted (longest first) once, then
# rebuilt only if aliases are ever added (the corpus merge above registers
# its aliases before the first lookup).
_TABLE: dict = {"n": -1, "rows": [], "by_key": {}}


def _alias_table() -> dict:
    if _TABLE["n"] != len(_ALIASES):
        rows = [(" " + _norm(a) + " ", _ALIASES[a])
                for a in sorted(_ALIASES, key=len, reverse=True) if _norm(a)]
        by_key: Dict[str, set] = {}
        for a, k in _ALIASES.items():
            by_key.setdefault(k, set()).add(_norm(a))
        for k in TUTORIALS:
            by_key.setdefault(k, set()).add(_norm(k))
        _TABLE.update(n=len(_ALIASES), rows=rows, by_key=by_key)
    return _TABLE


def key_norms(key: str) -> set:
    """Every normalised spelling that names ``key`` exactly (its own name
    and its aliases) — used to tell "winged swan" from "swan"."""
    return _alias_table()["by_key"].get(key, {_norm(key)})


def resolve_design(name: str) -> Optional[str]:
    """The canonical library key ("Winged Tulip") for a name or alias, or
    None. Longest alias wins, so composite names beat their base pattern."""
    if not name:
        return None
    key = " " + _norm(name) + " "
    for norm, canonical in _alias_table()["rows"]:
        if norm in key:                                # whole words only
            return canonical
    return None


def get_tutorial(name: str) -> Optional[dict]:
    """Fuzzy-retrieve a single tutorial dict by name/alias, or None."""
    canon = resolve_design(name)
    return TUTORIALS[canon] if canon else None


_HAYSTACKS: Dict[str, str] = {}


def _haystack(name: str) -> str:
    tut = TUTORIALS[name]
    text = _HAYSTACKS.get(name)
    if text is None:
        text = " ".join([
            name, tut["design_name"], tut["summary"], tut["difficulty"],
            " ".join(tut["milestones"]), tut["key_variable"],
            " ".join(tut["common_mistakes"]),
        ]).lower()
        _HAYSTACKS[name] = text
    return text


def search_tutorials(query: str) -> List[str]:
    """
    Return canonical pattern names matching a free-text query, ranked by
    relevance. Empty query returns all patterns ordered by difficulty.
    """
    order = {"Beginner": 0, "Intermediate": 1, "Advanced": 2, "Showpiece": 3}
    if not query or not query.strip():
        return sorted(TUTORIALS, key=lambda n: (order.get(TUTORIALS[n]["difficulty"], 9), n))

    q = query.strip().lower()
    canon = resolve_design(q)
    scored = []
    for name in TUTORIALS:
        # name/alias hits rank highest, then body text
        score = 100 if canon == name else 0     # the design the query names comes first
        if q in name.lower():
            score += 10
        score += _haystack(name).count(q)
        if score:
            scored.append((score, name))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [name for _, name in scored]
