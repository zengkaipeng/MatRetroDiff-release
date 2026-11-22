INTEGER_FEATURES = (
    "atom_idx",
    "group",
    "row",
    "valence",
    "is_metal",
    "is_transition_metal",
    "is_alkali",
    "is_alkaline",
)

CONTINUOUS_FEATURES = (
    "electronegativity",
    "atomic_radius",
    "atomic_mass",
)

TOKEN_FEATURES = INTEGER_FEATURES + CONTINUOUS_FEATURES
