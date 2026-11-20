"""The decentering subscale of the Experiences Questionnaire (EQ), 11 items rated 1–5 and summed
(11–55; higher = more decentering). The web page asks it three times: after the initial thought
and its emotions ("start"), at the end of the storm ("storm"), and at the end of the clearing
("clearing").

Fresco, D. M., Moore, M. T., van Dulmen, M. H. M., Segal, Z. V., Ma, S. H., Teasdale, J. D., &
Williams, J. M. G. (2007). Initial psychometric properties of the Experiences Questionnaire:
Validation of a self-report measure of decentering. Behavior Therapy, 38, 234–246.
"""

INSTRUCTIONS = "Please rate how often the following experiences occur for you."
SCALE = ["Never", "Rarely", "Sometimes", "Often", "All the time"]      # 1–5
ITEMS = [
    "I am better able to accept myself as I am.",
    "I can observe unpleasant feelings without being drawn into them.",
    "I notice that I don’t take difficulties so personally.",
    "I can treat myself kindly.",
    "I can separate myself from my thoughts and feelings.",
    "I have the sense that I am fully aware of what is going on around me and inside me.",
    "I can slow my thinking at times of stress.",
    "I can actually see that I am not my thoughts.",
    "I am consciously aware of a sense of my body as a whole.",
    "I can take time to respond to difficulties.",
    "I view things from a wider perspective.",
]
WHEN = ("start", "storm", "clearing")


def valid(answers):
    return len(answers) == len(ITEMS) and all(isinstance(a, int) and 1 <= a <= len(SCALE) for a in answers)


def score(answers):
    return sum(answers)
