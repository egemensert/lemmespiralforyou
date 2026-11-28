"""The study's questionnaires, asked on the web page before and after the session.

Before (while the first deck is being written, after the thought and its feeling):
- ses:            a few socioeconomic questions: education, parents' education, what they do,
                  household income, and the MacArthur ladder (subjective social status). Each has
                  "Prefer not to say". Following the APA Task Force on SES (2007) and Diemer et al.
                  (2013): objective markers (education, income, occupation) plus subjective status.
- eq_decentering: the decentering subscale of the Experiences Questionnaire, 11 items 1–5, summed (11–55)

After (after the look-back and the last "how do you feel?"):
- eq_decentering: the same 11 items again (pre → post is the study's main measure)
- r2t2:           the Reflection, Rumination and Thought in Technology scale, 9 items 1–5, three
                  subscales (reflection, rumination, self-focused thinking), each the mean of 3 items
- tsri_insight:   the Insight subscale of the Technology-Supported Reflection Inventory, 3 items 1–7, mean

Answers are 1-based indices into an item's options; a scale item's score is its index, an SES
item's value is its option label (None for "Prefer not to say" / "Don't know").

Adler, N. E., Epel, E. S., Castellazzo, G., & Ickovics, J. R. (2000). Relationship of subjective and
objective social status with psychological and physiological functioning. Health Psychology, 19, 586–592.
APA Task Force on Socioeconomic Status (2007). Report of the APA Task Force on Socioeconomic Status.
Bentvelzen, M., Niess, J., Woźniak, M. P., & Woźniak, P. W. (2021). The development and validation of
the Technology-Supported Reflection Inventory. CHI '21.
Diemer, M. A., Mistry, R. S., Wadsworth, M. E., López, I., & Reimers, F. (2013). Best practices in
conceptualizing and measuring social class in psychological research. ASAP, 13, 77–113.
Fresco, D. M., Moore, M. T., van Dulmen, M. H. M., Segal, Z. V., Ma, S. H., Teasdale, J. D., &
Williams, J. M. G. (2007). Initial psychometric properties of the Experiences Questionnaire:
Validation of a self-report measure of decentering. Behavior Therapy, 38, 234–246.
The R2T2 scale: https://dl.acm.org/doi/10.1145/3659615
"""

NO_ANSWER = ("Prefer not to say", "Don't know")

AGREE_5 = ["Strongly disagree", "Disagree", "Neither agree nor disagree", "Agree", "Strongly agree"]
AGREE_7 = ["Strongly disagree", "Disagree", "Somewhat disagree", "Neither agree nor disagree",
           "Somewhat agree", "Agree", "Strongly agree"]
EDUCATION = ["Less than high school", "High school diploma or equivalent", "Some college, no degree",
             "Associate degree", "Bachelor's degree", "Master's degree",
             "Doctoral or professional degree (PhD, MD, JD)"]


def scale(id, title, instructions, options, items):
    """A rating scale: every item has the same options, and its score is the option's number."""
    return {"id": id, "title": title, "instructions": instructions, "kind": "scale",
            "items": [{"id": i, "text": t, "options": options} for i, t in items]}


SES = {"id": "ses", "title": "About you", "kind": "choice",
       "instructions": "A few questions about your background. Pick the answer that fits best.",
       "items": [
           {"id": "education", "text": "What is the highest level of education you have completed?",
            "options": EDUCATION + ["Prefer not to say"]},
           {"id": "parent_education",
            "text": "What is the highest level of education either of your parents or guardians completed?",
            "options": EDUCATION + ["Don't know", "Prefer not to say"]},
           {"id": "occupation", "text": "Which best describes what you do now?",
            "options": ["Full-time student", "Employed full-time", "Employed part-time", "Self-employed",
                        "Unemployed and looking for work", "Not working (retired, caregiving, other)",
                        "Prefer not to say"]},
           {"id": "income", "text": "What was your household's total income last year, before taxes?",
            "options": ["Less than $25,000", "$25,000 to $49,999", "$50,000 to $74,999", "$75,000 to $99,999",
                        "$100,000 to $149,999", "$150,000 or more", "Don't know", "Prefer not to say"]},
           {"id": "ladder",                                  # the MacArthur Scale of Subjective Social Status
            "text": "Think of a ladder showing where people stand in the United States. At the top (10) are "
                    "people who are best off: the most money, the most education and the most respected "
                    "jobs. At the bottom (1) are people who are worst off: the least money, the least "
                    "education, and the least respected jobs or no job. Where would you place yourself?",
            "options": [f"{n} · top" if n == 10 else f"{n} · bottom" if n == 1 else str(n) for n in range(10, 0, -1)]
                       + ["Prefer not to say"]},
       ]}

EQ_DECENTERING = scale(
    "eq_decentering", "How you relate to your thoughts",
    "Please rate how often the following experiences occur for you.",
    ["Never", "Rarely", "Sometimes", "Often", "All the time"], [
        ("EQ1", "I am better able to accept myself as I am."),
        ("EQ2", "I can observe unpleasant feelings without being drawn into them."),
        ("EQ3", "I notice that I don’t take difficulties so personally."),
        ("EQ4", "I can treat myself kindly."),
        ("EQ5", "I can separate myself from my thoughts and feelings."),
        ("EQ6", "I have the sense that I am fully aware of what is going on around me and inside me."),
        ("EQ7", "I can slow my thinking at times of stress."),
        ("EQ8", "I can actually see that I am not my thoughts."),
        ("EQ9", "I am consciously aware of a sense of my body as a whole."),
        ("EQ10", "I can take time to respond to difficulties."),
        ("EQ11", "I view things from a wider perspective."),
    ])

R2T2 = scale(
    "r2t2", "Using this app", "How much do you agree with each statement about the app you just used?", AGREE_5, [
        ("REF1", "Using this technology made me conscious of my behaviors."),
        ("REF2", "This technology helps me to be able to reflect more easily on my actions."),
        ("REF3", "This technology supports reflecting on my behaviors as an ongoing activity."),
        ("RUM1", "This technology can put me in a negative thought cycle."),
        ("RUM2", "This technology makes me more likely to ruminate about a past situation."),
        ("RUM3", "Using this technology can make me ruminate or dwell over things that happened for a long time afterward."),
        ("THK1", "This technology makes me feel that it is important to me to understand what my feelings mean."),
        ("THK2", "This technology supports me in usually knowing why I feel the way I do."),
        ("THK3", "This technology makes me feel that it is important to me to be able to understand how my thoughts arise."),
    ])
R2T2_SUBSCALES = {"reflection": "REF", "rumination": "RUM", "thinking": "THK"}
# RUM1–3 ask about a harm (higher = worse), unlike every other app item: the page flags them.
NEGATIVE = "Heads-up: this one is about a bad effect. Here, agreeing (a higher number) means the app made things worse."
for it in R2T2["items"]:
    if it["id"].startswith("RUM"):
        it["note"], it["negative"] = NEGATIVE, True

TSRI_INSIGHT = scale(
    "tsri_insight", "What you take from it", "How much do you agree with each statement about the app you just used?",
    AGREE_7, [
        ("INS1", "Using the system has led to a wake-up call to make changes in my life."),
        ("INS2", "As a result of using the system, I have changed how I approach things."),
        ("INS3", "Using the system gives me ideas on how to overcome challenges."),
    ])

INSTRUMENTS = {x["id"]: x for x in (SES, EQ_DECENTERING, R2T2, TSRI_INSIGHT)}
SCHEDULE = {"pre": ["ses", "eq_decentering"], "post": ["eq_decentering", "r2t2", "tsri_insight"]}


def valid(instrument, answers):
    items = INSTRUMENTS[instrument]["items"]
    return len(answers) == len(items) and all(isinstance(a, int) and 1 <= a <= len(it["options"])
                                              for a, it in zip(answers, items))


def score(instrument, answers):
    """The instrument's scores: each item's answer by id, plus the totals the literature uses."""
    x = INSTRUMENTS[instrument]
    if x["kind"] == "choice":
        labels = [it["options"][a - 1] for it, a in zip(x["items"], answers)]
        out = {it["id"]: (None if label in NO_ANSWER else label) for it, label in zip(x["items"], labels)}
        if out.get("ladder"):
            out["ladder"] = int(out["ladder"].split()[0])
        return out
    by = {it["id"]: a for it, a in zip(x["items"], answers)}
    mean = lambda ks: round(sum(by[k] for k in ks) / len(ks), 3)
    if instrument == "eq_decentering":
        return {"items": by, "total": sum(answers)}                       # 11–55
    if instrument == "r2t2":
        return {"items": by, **{name: mean([k for k in by if k.startswith(p)]) for name, p in R2T2_SUBSCALES.items()}}
    return {"items": by, "mean": mean(list(by))}                          # tsri_insight: 1–7


def due(taken, when):
    """The next instrument of `when` not yet answered, or None."""
    return next((i for i in SCHEDULE[when] if (when, i) not in taken), None)
