"""Printed model names. VanillaMF denotes the published fixed-query architecture and its PU0 emulation.

At PU200, VanillaMF is the tracker with the 2,048-hit window (Daniel, 2026-12-08: "VanillaMF is always 2048"), so
WINDOW_2048 prints as plain VanillaMF; other tracker windows keep their explicit label. The hit filter has its own
window. Hit filters are named
after the model they were trained with (VanillaMF filter, GraphMF filter, RopeMF filter). These are display strings
only: run names, result keys, tags and macro names keep the historical EdgeGeo / FlexGeo spelling.
"""

GNN = 'GNN'
CKF_TRACKS = 'CKF tracks'
VANILLA_MF = 'VanillaMF'
GRAPH_MF = 'GraphMF'
ROPE_MF = 'RopeMF'
DYNKNN = f'{GRAPH_MF}-kNN'
DEFAULT_MASKFORMER = VANILLA_MF
WINDOW_512 = f'{VANILLA_MF}, window 512'
WINDOW_2048 = VANILLA_MF
WINDOW_4096 = f'{VANILLA_MF}, window 4096'
VANILLA_FILTER = f'{VANILLA_MF} filter'
GRAPH_FILTER = f'{GRAPH_MF} filter'
ROPE_FILTER = f'{ROPE_MF} filter'

# Historical spellings in result files and run metadata -> printed names, longest first.
_RENAMES = (('FlexGeo with edge-aware filter', f'{ROPE_MF} with {GRAPH_FILTER}'),
            ('FlexGeo, edge-aware filter', f'{ROPE_MF}, {GRAPH_FILTER}'),
            ('FlexGeo + EdgeGeo filter', f'{ROPE_MF} + {GRAPH_FILTER}'),
            ('EdgeGeo + dynamic kNN', DYNKNN), ('EdgeGeo + dynKNN', DYNKNN),
            ('EdgeGeo', GRAPH_MF), ('FlexGeo', ROPE_MF))


def display(text):
    """Printed form of a label that may carry a historical model name."""
    for old, new in _RENAMES:
        text = text.replace(old, new)
    return text


def table_header(name):
    """Wrap long model names in narrow TeX table columns."""
    return name


if __name__ == '__main__':
    # The standalone TikZ pipeline figures use the same labels as the plots.
    print(r'\newcommand{\PaperGNN}{' + GNN + '}')
    print(r'\newcommand{\PaperCKFTracks}{' + CKF_TRACKS + '}')
    print(r'\newcommand{\PaperWideMaskFormer}{' + WINDOW_2048 + '}')
    print(r'\newcommand{\PaperVanillaMF}{' + VANILLA_MF + '}')
    print(r'\newcommand{\PaperGraphMF}{' + GRAPH_MF + '}')
    print(r'\newcommand{\PaperRopeMF}{' + ROPE_MF + '}')

# The paper prints the PU200 test split as 10,000 events everywhere (Daniel, 2026-12-08). The computations use the
# cohorts they were run on (9,998 events after two events without truth particles, or 9,881 without the development
# events); only the printed count is rounded to the size of the split.
PAPER_TEST_EVENTS = 10_000
