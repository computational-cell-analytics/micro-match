
SUPERVISED = [
    "UNet",
    "UNETR (SAM)",
    "UNETR (microSAM-lm)",
    "UNETR (microSAM-em)",
    "UNETR (SAM2)",
    "UNETR (DINOv2)",
    "UNETR (DINOv3)",
]

SEMISUPERVISED = [
    "FixMatch",
    "MeanTeacher",
    "FixMatch + UNETR (SAM)",
    "FixMatch + UNETR (microSAM-lm)",
    "FixMatch + UNETR (microSAM-em)",
    "MeanTeacher + UNETR (SAM)",
    "MeanTeacher + UNETR (microSAM-lm)",
    "MeanTeacher + UNETR (microSAM-em)",
    "MicroMatch (SAM)",
    "MicroMatch (microSAM-lm)",
    "MicroMatch (microSAM-em)",
]

F1_SCORES = {
    "UNet": 0.75,
    "UNETR (SAM)": 0.80,
    "UNETR (microSAM-lm)": 0.82,
    "UNETR (microSAM-em)": 0.83,
    "UNETR (SAM2)": 0.81,
    "UNETR (DINOv2)": 0.79,
    "UNETR (DINOv3)": 0.78,
    "FixMatch": 0.70,
    "MeanTeacher": 0.72,
    "FixMatch + UNETR (SAM)": 0.78,
    "FixMatch + UNETR (microSAM-lm)": 0.80,
    "FixMatch + UNETR (microSAM-em)": 0.81,
    "MeanTeacher + UNETR (SAM)": 0.79,
    "MeanTeacher + UNETR (microSAM-lm)": 0.81,
    "MeanTeacher + UNETR (microSAM-em)": 0.82,
    "MicroMatch (SAM)": 0.82,
    "MicroMatch (microSAM-lm)": 0.83,
    "MicroMatch (microSAM-em)": 0.84,
}
