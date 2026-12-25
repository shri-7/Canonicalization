"""Original synthetic sources and predeclared gold labels. No user material."""

from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader

FACTS = (
    "A neural network is a sequence of parameterized transformations.",
    "Hidden layers transform the input before prediction.",
    "A prediction can be compared with a training label.",
    "A loss measures disagreement with the target.",
    "Gradients carry information about local changes in loss.",
    "A training step updates the weights.",
    "Validation uses examples held apart from training.",
    "For example, a classifier may predict one of three labels.",
    "Gradient Descent is an iterative optimization method.",
    "Each step uses a learning rate.",
    "The learning rate is 0.01.",
    "The method converges on this trial.",
    "The learning rate is 0.05.",
    "The method does not converge on this trial.",
    "A large step can overshoot a minimum.",
    "Derivatives measure local rates of change.",
    "The slope of a tangent gives the derivative at a point.",
    "Pollination transfers pollen to a receptive stigma.",
    "Bees can carry pollen between flowers.",
)
DUPLICATES = (
    ("Gradient Descent is defined as an iterative optimization method.", FACTS[8]),
    (FACTS[9], FACTS[9]),
)
ORDER = (("Derivatives", "Gradient Descent"), ("Gradient Descent", "Neural Networks"))
SOURCES = ("Applied Learning", "Optimization", "Field Notes")
CONCEPTS = {
    (SOURCES[0], 1): "Neural Networks",
    (SOURCES[0], 2): "Gradient Descent",
    (SOURCES[1], 1): "Gradient Descent",
    (SOURCES[1], 2): "Derivatives",
    (SOURCES[2], 1): "Pollination",
    (SOURCES[2], 2): "Pollination",
}


def diagram(scan=False):
    im = Image.new("RGB", (960, 330), "#edf5f2")
    pen = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=30)
    if scan:
        pen.text((55, 34), "Field sketch   /   Pollen transfer", font=font, fill="#154d54")
        for x in (215, 740):
            for dx, dy in ((-54, 0), (54, 0), (0, 54), (0, -54)):
                pen.ellipse((x + dx - 32, 180 + dy - 32, x + dx + 32, 180 + dy + 32), fill="#84bbb2")
            pen.ellipse((x - 36, 144, x + 36, 216), fill="#d69323")
        pen.line((330, 180, 603, 180), fill="#154d54", width=5)
        pen.polygon([(600, 162), (635, 180), (600, 198)], fill="#154d54")
    else:
        pen.line((110, 40, 110, 260, 890, 260), fill="#557883", width=4)
        pen.text((24, 20), "Loss", font=font, fill="#154d54")
        pen.text((388, 278), "Parameter value", font=font, fill="#154d54")

        def y(x):
            return 230 - int((x - 490) ** 2 / 790)

        pen.line([(x, y(x)) for x in range(120, 880)], fill="#176b65", width=6)
        for i, x in enumerate((840, 710, 600, 532)):
            pen.ellipse((x - 10, y(x) - 10, x + 10, y(x) + 10), fill="#ce7625")
            pen.text((x - 12, y(x) - 50), str(i + 1), font=font, fill="#154d54")
    return ImageReader(im)


def corpus():
    def pdf(pages):
        out = BytesIO()
        c = Canvas(out, pagesize=(600, 800), invariant=1)
        for heading, lines, kind in pages:
            if kind == "scan":
                c.drawImage(diagram(True), 45, 255, 510, 175)
            else:
                c.setFont("Helvetica-Bold", 20)
                c.drawString(46, 735, heading)
                y = 686
                for line in lines:
                    c.setFont(
                        "Helvetica-Bold" if line.startswith("1.") else "Helvetica",
                        14 if line.startswith("1.") else 11,
                    )
                    c.drawString(46, y, line)
                    y -= 26
                if kind == "plot":
                    c.drawImage(diagram(), 46, y - 138, 410, 140)
                    c.drawString(
                        46, y - 160, "Figure 1. Four steps toward the minimum of a quadratic loss."
                    )
                if heading.endswith("Gradient Descent") and "w_next = w - rate * gradient" in lines:
                    c.grid([46, 160, 300], [94, 122, 150, 178])
                    for y, pair in zip((159, 131, 103), (("Trial", "Rate"), ("A", "0.01"), ("B", "0.05"))):
                        c.drawString(55, y, pair[0])
                        c.drawString(170, y, pair[1])
            c.showPage()
        c.save()
        return out.getvalue()

    return dict(
        zip(
            SOURCES,
            (
                pdf(
                    [
                        (
                            "Chapter 1 Neural Networks",
                            [
                                "Prerequisite: Gradient Descent.",
                                *FACTS[:4],
                                "1.1 Training and validation",
                                *FACTS[4:8],
                            ],
                            "",
                        ),
                        ("Chapter 2 Gradient Descent", list(FACTS[8:12]), "plot"),
                    ]
                ),
                pdf(
                    [
                        (
                            "Chapter 1 Gradient Descent",
                            [
                                "Prerequisite: Derivatives.",
                                DUPLICATES[0][0],
                                FACTS[9],
                                "w_next = w - rate * gradient",
                                *FACTS[12:15],
                            ],
                            "plot",
                        ),
                        ("Chapter 2 Derivatives", list(FACTS[15:17]), ""),
                    ]
                ),
                pdf([("Chapter 1 Pollination", list(FACTS[17:]), ""), ("", [], "scan")]),
            ),
        )
    )


# Separate, labeled stress cases for equality under one topic and one section.
# Unlike the PDF fixture these include free paraphrases and plausible near misses.
CLAIM_PAIRS = (
    (
        "An epoch is one pass through the training set.",
        "An epoch is defined as one pass through the training set.",
        True,
    ),
    ("The step size is fixed during training.", "The step size is fixed during training.", True),
    ("Water changes to vapor during evaporation.", "Evaporation converts liquid water to vapor.", True),
    ("The queue removes the oldest item first.", "Items leave the queue in arrival order.", True),
    ("A triangle has three sides.", "Every triangle is a three-sided polygon.", True),
    ("The step size is fixed during training.", "The step size is not fixed during training.", False),
    ("The sample mass is 10 mg.", "The sample mass is 10 g.", False),
    ("The sample mass is 10 mg.", "The sample mass is 20 mg.", False),
    ("Alice transfers the token to Bob.", "Bob transfers the token to Alice.", False),
    ("The method requires a convex loss.", "The method can use a convex loss.", False),
)
