"""
feedback.py — coaching feedback from raw scores. Fully offline.

``rule_based_feedback`` turns the engine's scores into structured coaching;
``wbc_grade`` maps an overall score to a word for it. Walkthroughs
for designs outside the library come from ``latte_coach.reverse`` (the pour
primitive grammar), not from any API.
"""

# Keys every feedback dict must provide, so the UI can rely on them.
FEEDBACK_KEYS = (
    "pattern_identified", "overall_impression",
    "contrast_feedback", "definition_feedback", "symmetry_feedback",
    "centering_feedback", "coverage_feedback", "texture_feedback",
    "sheen_feedback", "crema_feedback",
    "top_improvement", "technique_tips",
)


# ---------------------------------------------------------------------------
# Grade words (LEO's own bands; despite the old function name, not the WBC's)
# ---------------------------------------------------------------------------
def wbc_grade(score: float) -> tuple[str, str]:
    """Return (label, emoji) for a 0–100 overall score."""
    if score >= 85:
        return "Excellent", "🏆"
    if score >= 70:
        return "Proficient", "🥇"
    if score >= 55:
        return "Developing", "🥈"
    if score >= 40:
        return "Needs Work", "🥉"
    return "Significant Issues", "⚠️"


# ---------------------------------------------------------------------------
# Rule-based feedback
# ---------------------------------------------------------------------------
def rule_based_feedback(scores: dict) -> dict:
    """Structured feedback from score thresholds. Always available."""
    contrast   = scores.get("contrast_score", 0)
    definition = scores.get("definition", 0)
    symmetry   = scores.get("symmetry", 0)
    centering  = scores.get("centering", 0)
    coverage   = scores.get("surface_coverage", 0)
    texture    = scores.get("texture", 0)
    sheen      = scores.get("sheen", 0)
    crema      = scores.get("crema_quality", 0)
    overall    = scores.get("overall", 0)

    def band(value, high, mid, msgs):
        """Pick msgs[0/1/2] for high / mid / low bands."""
        return msgs[0] if value >= high else msgs[1] if value >= mid else msgs[2]

    contrast_msg = band(contrast, 80, 60, [
        "Strong contrast between the white microfoam and brown crema — the design pops visually.",
        "Moderate contrast. The foam may be slightly under-textured or the espresso was light. "
        "Aim for silk-like microfoam and a darker, fresh crema.",
        "Low contrast — foam and crema are hard to distinguish. Check milk temperature "
        "(60-65 °C) and pour within 30 s of pulling the shot.",
    ])
    definition_msg = band(definition, 75, 50, [
        "Boundaries between foam and crema are sharp and well-defined.",
        "Edges show moderate sharpness. Lower the pitcher tip closer to the surface during "
        "the detail phase to tighten lines.",
        "Blurry, feathered edges throughout. Usually over-aerated milk (large bubbles) or the "
        "pitcher held too high. Aim for a flat, glossy surface before the pattern.",
    ])
    symmetry_msg = band(symmetry, 75, 50, [
        "Good bilateral symmetry — the left and right halves are well-balanced.",
        "Slight asymmetry. Pour from exactly the 6 o'clock handle position and keep wrist "
        "oscillation even.",
        "Significant asymmetry — the pour likely drifted during oscillation. Practise the wrist "
        "wiggle with equal amplitude on both sides.",
    ])
    centering_msg = band(centering, 80, 55, [
        "Design is well-centred in the cup.",
        "Slightly off-centre. Use the handle as a consistent axis reference before pouring.",
        "Noticeably off-centre. Steady your elbow, tilt the cup consistently, and start the pour "
        "at the cup's geometric centre.",
    ])
    coverage_msg = band(coverage, 75, 50, [
        "Excellent surface coverage — the design fills the cup confidently.",
        "Coverage is adequate but the design could be larger. Increase milk volume slightly or "
        "start the pattern phase earlier.",
        "Under-coverage: the design fills less than half the surface. Often the cup was levelled "
        "too early. Hold the tilt until foam pushes the design near the rim.",
    ])
    texture_msg = band(texture, 80, 55, [
        "Smooth, glossy microfoam — no significant bubbles or mottling detected.",
        "Some surface bubbles or patchiness. Swirl and tap the pitcher before pouring.",
        "Large bubbles / blotchy foam dominate. Re-learn the stretch phase: aerate only briefly "
        "at the start, then bury the wand tip to spin a vortex.",
    ])

    sheen_msg = band(sheen, 75, 45, [
        "Foam looks glossy and wet — that mirror-like sheen is exactly right.",
        "Foam looks a little dull. Pour sooner after texturing and keep the milk "
        "moving so it stays fluid (note: sheen also depends on your lighting).",
        "Matte, dry-looking foam — usually over-stretched or stood too long. "
        "Aerate less and pour within ~20 s (this metric is lighting-sensitive).",
    ])
    crema_msg = band(crema, 75, 50, [
        "Even, warm hazelnut crema — a great canvas for the design.",
        "Crema is slightly pale or uneven. Dial in a fresh shot and pour onto it "
        "promptly before the crema thins.",
        "Crema looks pale, grey, or patchy — check grind/extraction and use the "
        "shot within ~30 s so the crema is still rich and even.",
    ])

    tips = []
    if contrast < 65:
        tips.append("Steam milk to 62-65 °C and pour within 20 s to preserve microfoam texture.")
    if definition < 60:
        tips.append("Lower your pitcher spout to just above the foam during the pattern phase.")
    if symmetry < 60:
        tips.append("Practise consistent wrist oscillation: ~1 cm side-to-side at steady frequency.")
    if centering < 65:
        tips.append("Always start your pour at dead-centre before introducing movement.")
    if coverage < 55:
        tips.append("Delay levelling the cup until foam nearly reaches the rim.")
    if texture < 60:
        tips.append("Visible bubbles: purge the wand, stretch only 2-3 s, then keep the tip "
                    "submerged in a whirlpool. Tap and swirl before pouring.")
    if sheen < 55:
        tips.append("Dull foam: pour within ~20 s of texturing and keep the milk swirling so it "
                    "stays glossy and fluid right up to the pour.")
    if crema < 55:
        tips.append("Weak crema: dial in a fresh espresso shot and pour onto it within ~30 s, "
                    "before the crema thins and pales.")
    if not tips:
        tips.append("Maintain your technique — focus on speed consistency and pour height.")

    return {
        "pattern_identified": "Unknown (pattern recognition unavailable)",
        "overall_impression": f"Overall score of {overall}/100. {wbc_grade(overall)[0]}.",
        "contrast_feedback":  contrast_msg,
        "definition_feedback": definition_msg,
        "symmetry_feedback":  symmetry_msg,
        "centering_feedback": centering_msg,
        "coverage_feedback":  coverage_msg,
        "texture_feedback":   texture_msg,
        "sheen_feedback":     sheen_msg,
        "crema_feedback":     crema_msg,
        "top_improvement":    tips[0],
        "technique_tips":     tips[:3],
    }
