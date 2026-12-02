"""Evaluation constants, defaults and detector selections; no optional dependencies."""

DEFAULT_MIN_MEASUREMENTS = 7
DEFAULT_PT_MIN_GEV = 1.0
DEFAULT_ETA_MAX = 3.0
DEFAULT_BFIELD_TESLA = 3.0
DEFAULT_CHI2_CUT = 100.0
DEFAULT_MAX_HOLES = 2
DEFAULT_MAX_OUTLIERS = 2
RESOLUTION_FIT_ITERATIONS = 3
RESOLUTION_FIT_NSIGMA = 3.0
RESOLUTION_FIT_MIN_ENTRIES = 10
POOLED_MIN_ENTRIES = 100

# TrackTruthMatcher (matchingRatio, doubleMatching): purity, and optionally completeness.
WORKING_POINTS = {
    "very_loose": (0.5, True),
    "loose": (0.75, False),
    "tight": (0.9, True),
    "perfect": (1.0, True),
}
DEFAULT_WORKING_POINT = "very_loose"
TRUTH_MATCHING_RATIO = WORKING_POINTS[DEFAULT_WORKING_POINT][0]

# Report order; selection_cuts in eval.py defines the native ACTS cuts.
SELECTIONS = ("physics", "physics_hs", "technical")
DEFAULT_SELECTION = "physics"
# Historical summaries use bare level names for this selection.
LEGACY_SELECTION = "technical"

# Reco pT headroom accommodates fit-resolution smearing at the truth-particle cut.
RECO_PT_CUT = 0.9

SEED_MIN_TRANSVERSE_DISTANCE_MM = 10.0

# Prompt production-vertex window around the beamline origin (ParticleSelector rhoMax/absZMax).
PROMPT_RHO_MAX_MM = 2.0
PROMPT_ABS_Z_MAX_MM = 200.0

# ColliderML hard-scatter vertex; ParticleSelector uses a half-open vertex-ID range.
HARD_SCATTER_VERTEX_ID = 1

# Samples always scored; "reference" is added only when tracks_dir is given.
ALWAYS_ON_SAMPLES = ("truth", "input")

# ParticleSelector fields converted from mm or GeV when the chain is built.
SELECTOR_UNITS = {"ptMin": "GeV", "ptMax": "GeV", "rhoMax": "mm", "absZMax": "mm"}

# Gen3 ODD pixel and short-strip volumes. Long strips need stereo pairing
# across layers to form space points, which is not implemented.
PIXEL_SHORTSTRIP_VOLUMES = (
    9, 10, 11, 12, 21, 22, 23, 24, 25, 26, 27, 36, 37, 38, 39, 40, 41, 42,  # pixel
    48, 49, 50, 51, 59, 60, 61, 62, 63, 64, 72, 73, 74, 75, 76, 77,  # shortstrip
)
