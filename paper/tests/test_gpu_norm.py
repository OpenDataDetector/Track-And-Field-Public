from figscripts.figures.gpu_norm import RESULTS, table


def test_gpu_norm_rows():
    text = table(RESULTS)
    rows = [line for line in text.splitlines() if ' & ' in line]
    assert rows[0] == r'Model & Hit filter & Decoder masks & Hits & A100 step [s] \\'
    assert rows[1] == r'GraphMF & GraphMF & default & 34,374 & 2.36 (2.15--2.62) \\'
    assert r'RopeMF & RopeMF (0.055) & contiguous & 111,244 & 4.30 (3.99--5.07) \\' in rows
    logged = rows[-5:]
    assert [row.rsplit(' & ', 1)[1] for row in logged] == [r'2.87 \\', r'8.10 \\', r'2.57 \\', r'7.25 \\', r'7.27 \\']
    assert logged[2].startswith('GraphMF-kNN & GraphMF & contiguous')
    assert r'\newtext' not in text and text.count(r'\begin{tabular}') == 1
