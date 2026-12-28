"""Recompute R5 statistics and check the archived results. No network access."""
from src.metrics import main, base, out, root, scores, write, a, b, R
import csv
import numpy as np


def check_file(name):
    def read(folder):
        with (folder/name).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    computed, original = read(out), read(root/'expected')
    assert len(computed) == len(original)
    for row, ref in zip(computed, original):
        assert row.keys() == ref.keys()
        for key, val in ref.items():
            if val != row[key]:
                np.testing.assert_allclose(float(row[key]), float(val), atol=1e-7, rtol=1e-8)


def overlap(s):
    return 100*np.mean([len(set(s[i]) & set(s[j])) / len(s[i]) for i,j in zip(a,b)])


def controls():
    val = np.load(base/'validation.npz')
    extra = np.load(base/'controls.npz')
    rows, summary, matched, moves = [], [], [], []
    for key in ['kmeans','HiE','HiE05','ours']:
        p = val[key] if key == 'kmeans' else extra[key]
        x = scores(p,val['y'],val['g'])[0]
        rows.append(dict(rule=key, macro=x['macro'], flip=x['flip'], cross=x['flip']-x['within']))
    write('calibration.csv',rows)
    for dataset in ['wild','doc']:
        plan = np.load(base/f'{dataset}_plan.npz')
        d = np.load(base/f'{dataset}.npz')
        y, g = d['y'], d['g']
        C = len(g)
        ids, labels = plan['train_ids'],plan['train_y']
        labels_by_id = dict(zip(ids,labels))
        def counts(s):
            return np.bincount([labels_by_id[i] for i in s], minlength=C)
        random, km = plan['random'],plan['kmeans']
        pairs = plan['pairs']-2062
        assert len(set(pairs.ravel())) == R
        for block in pairs.reshape(10,3,2):
            assert len(set(block.ravel()))==3 and len(set(map(tuple,block)))==3
        def audit(s,pool):
            assert len(set(s))==16*C and set(s)<=set(pool)
            assert np.all(counts(s)==16)
        for j,pool in enumerate(plan['pool']):
            assert len(set(pool))==len(pool)
            assert np.array_equal(counts(pool),16+(counts(ids)-16+1)//2)
            for s in [random[j],km[j]]:
                audit(s,pool)
            if dataset=='wild':
                for k in ['centroid','kcenter']:
                    audit(extra[k][j],pool)
        for n,(i,j) in enumerate(pairs):
            left,right = plan['matched'][n]
            audit(left,plan['pool'][i])
            audit(right,plan['pool'][j])
            assert np.array_equal(counts(set(left)&set(right)),counts(set(km[i])&set(km[j])))
        for k in (['random','centroid','kcenter','kmeans'] if dataset=='wild' else ['random','kmeans']):
            summary.append(dict(dataset=dataset,selection=k,overlap=overlap(extra[k] if k in extra else plan[k])))
        for model in ['zs','lp','tip']:
            p = d[model][pairs]
            q = plan[model+'_matched']
            def flip(x):
                ok = x==y
                return 100*(ok[:,0]!=ok[:,1]).mean(1)
            diff = flip(p)-flip(q)
            half = 2.262157*diff.reshape(10,3).mean(1).std(ddof=1)/np.sqrt(10)
            matched.append(dict(dataset=dataset,model=model,matched=flip(q).mean(),kmeans=flip(p).mean(),
                                delta=diff.mean(),low95=diff.mean()-half,high95=diff.mean()+half))
            before,after = [scores(d[model+s],y,g)[-1] for s in ['','_crop']]
            for i,u in enumerate('CWX'):
                for j,v in enumerate('CWX'):
                    moves.append(dict(dataset=dataset,model=model,before=u,after=v,count=int(((before==i)&(after==j)).sum())))
    write('overlap.csv',summary)
    write('matched.csv',matched)
    write('single.csv',moves)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Please run without -O. Assertions check the experiment design.')
    main()
    controls()
    for file in sorted((root/'expected').glob('*.csv')):
        check_file(file.name)
        print('PASS',file.name)
    print('Recomputed results:',out)

