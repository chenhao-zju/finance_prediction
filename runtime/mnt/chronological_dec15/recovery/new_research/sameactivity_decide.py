"""Only pre-2018 model matching and historical performance may enter this decision."""
from memoryhalf_review import *
def run():
    assert __debug__
    base=get(ROOT/'pack_history.json')
    assert base['code']==sha(ROOT/'pack_history.py') and base['rows']==6214577
    configs={n:review(n,base) for n in ["habitplain","habitodd"]}
    for n,q in configs.items():
        print(n,q['entries'],q['nominated'],q['approved'])
        if q['leader'] is not None:print(q['tested'][q['leader']])
    passed=[(n,j) for n in configs for j in configs[n]['approved']]
    def rank(v):
        n,j=v;z=configs[n]['tested'][str(j)]
        return z['minimum'],z['min_omit'],z['lower'],-j
    chosen=max(passed,key=rank,default=None)
    result=dict(script=sha(Path(__file__)),validator=sha(ROOT/'memoryhalf_review.py'),reset=sha(ROOT/'afterpack_review.py'),transform=sha(ROOT/'sameactivity_effect.py'),
                source=sha(ROOT/'pack_history.json'),evidence=configs,approved=[list(t) for t in passed],
                selection='Both initialization schemes must pass, then best worst half year, omitted month and lower confidence bound.')
    if chosen:
        n,j=chosen
        result.update(family=n,choice=j,rule=configs[n]['tested'][str(j)]['rule'])
    else:result.update(family=None,choice=None,rule=None)
    print('selected',chosen,result['rule'])
    f=ROOT/'sameactivity_decision.json'
    if f.exists():assert get(f)==result
    else:
        with f.open('x') as h:json.dump(result,h,ensure_ascii=False,indent=2)
if __name__=='__main__':run()

