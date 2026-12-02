"""Default MaskFormer denotes the published fixed-query architecture and its PU0 emulation.

Use the explicit tracker window for a PU200 measurement. The hit filter has its own window.
"""

GNN = 'GNN'
CKF_TRACKS = 'CKF tracks'
DEFAULT_MASKFORMER = 'Default MaskFormer'
WINDOW_512 = 'Window-512 MaskFormer'
WINDOW_2048 = 'Window-2,048 MaskFormer'
WINDOW_4096 = 'Window-4,096 MaskFormer'


def table_header(name):
    """Wrap long model names in narrow TeX table columns."""
    if name == WINDOW_2048:
        return r'\shortstack{' + name.replace(' ', r'\\') + '}'
    if name == 'EdgeGeo + dynamic kNN':
        return r'\shortstack{EdgeGeo +\\dynamic kNN}'
    return name


if __name__ == '__main__':
    # The standalone TikZ pipeline figures use the same labels as the plots.
    print(r'\newcommand{\PaperGNN}{' + GNN + '}')
    print(r'\newcommand{\PaperCKFTracks}{' + CKF_TRACKS + '}')
    print(r'\newcommand{\PaperWideMaskFormer}{' + WINDOW_2048 + '}')
