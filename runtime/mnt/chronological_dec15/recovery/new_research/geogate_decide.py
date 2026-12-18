"""Only pre-2018 model matching and historical performance may enter this decision."""
from quantreview import *
def run():
    assert __debug__
    a=get(ROOT/'geonet_archive.json');tr=get(ROOT/'triple_archive.json')
    assert a['prior']==sha(ROOT/'triple_archive.json') and tr['code']==sha(ROOT/'triple_source.py')
    assert a['code']==sha(ROOT/'geonet_source.py') and a['rows']==6214577
    assert sorted(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    proof=a['proof'];older=tr['years']['2016']
    assert proof['keys']==older['keys'] and proof['train']==older['train'][2]
    assert proof['last']==older['ends'][2]<int(np.datetime64('2016-01','m').astype(int))
    assert set(a['models'])=={'zero_e04','zero_e08','relative_e04','relative_e08'}
    assert max(q['maximum'] for q in a['models'].values())<1.e-7 and len(a['counts'])==51
    print(proof['train'],np.datetime64(proof['last'],'m'),[q['maximum'] for q in a['models'].values()])
    base=get(ROOT/'survivalcurve_history.json')
    assert base['code']==sha(ROOT/'survivalcurve_history.py') and base['rows']==6214577
    configs={n:review(n,base) for n in ['geosafe','geostate']}
    for n,q in configs.items():
        print(n,q['entries'],q['nominated'],q['approved'])
        if q['leader'] is not None:print(q['tested'][q['leader']])
    passed=[(n,j) for n in configs for j in configs[n]['approved']]
    def rank(v):
        n,j=v;z=configs[n]['tested'][str(j)]
        return z['minimum'],z['min_omit'],z['lower'],-j
    chosen=max(passed,key=rank,default=None)
    result=dict(script=sha(Path(__file__)),validator=sha(ROOT/'quantreview.py'),archive=sha(ROOT/'geonet_archive.json'),
                source=sha(ROOT/'survivalcurve_history.json'),evidence=configs,approved=[list(t) for t in passed],
                selection='Only eligible candidates, then best worst half year, omitted month and lower confidence bound.')
    if chosen:
        n,j=chosen
        result.update(family=n,choice=j,rule=configs[n]['tested'][str(j)]['rule'])
    else:result.update(family=None,choice=None,rule=None)
    print('selected',chosen,result['rule'])
    f=ROOT/'geogate_decision.json'
    if f.exists():assert get(f)==result
    else:
        with f.open('x') as h:json.dump(result,h,ensure_ascii=False,indent=2)
if __name__=='__main__':run()


