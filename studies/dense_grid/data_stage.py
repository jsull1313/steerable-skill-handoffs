import sys
from pathlib import Path
from design import ROOT,describe
from data import collect_row,merge,collect_cell
if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='pilot':
        from parity import check
        check()
        describe()
        for cell in (0,1919,1920,3839):collect_cell(cell)
        print('Full-size expert collection and lossless serialization pilot passed.',flush=True)
    elif stage=='collect':collect_row(int(sys.argv[2]))
    elif stage=='merge':merge()
    else:raise ValueError(stage)
