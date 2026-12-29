"""図郭ごとの結果の CSV に、選んだ候補の番号・確率・答えとの差（公開の検査の前）を足し、決められない図郭の一覧を書く。

使い方: python low_margin.py <図郭の枚数> <全部の図郭の確率 .pkl> <evaluate.py の CSV> <出力 .csv> <下限> <city_code>...
"""
import sys, csv, pickle
from cities import workdir
from label import labels, OK
import model as M

COLS = ['city', 'file', 'sheet', 'parcels', 'candidates', 'k', 'prob', 'selected', 'published', 'n_true', 'median_error', 'within5', 'over30', 'first_error', 'right_in_candidates', 'scale']
if __name__ == '__main__':
    sheets, src, ev, out, cut, *cities = sys.argv[1:]
    P = {(x['file'], x['sheet']): x for x in pickle.load(open(src, 'rb'))}; added = {(r['file'], r['sheet']): int(r['added']) for r in csv.DictReader(open(ev))}
    with open(out, 'w', newline='') as f:
        o = csv.DictWriter(f, COLS); o.writeheader()
        for c in cities:
            lab = labels(workdir(c, sheets))
            for s in M.load([c], sheets):
                key = (s['file'], s['sheet']); x = P[key]; L = [lab[i] for i in s['index']]; l = L[x['k']]; r = s['rows']
                o.writerow(dict(city=c, file=s['file'], sheet=s['sheet'], parcels=r[0]['n_parcels'], candidates=len(r), k=x['k'], prob=round(x['prob'], 4), selected=int(x['prob'] >= float(cut)),
                                published=added.get(key, 0), scale=round(r[x['k']]['scale'], 4),
                                **(dict(n_true=l['n_true'], median_error=round(l['err'], 2), within5=l['within5'], over30=l['over30'], first_error=round(L[0]['err'], 2),
                                        right_in_candidates=int(any(y['err'] <= OK for y in L))) if l else {})))
