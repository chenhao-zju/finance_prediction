"""Select only by the 2016/17 chronological rule shared by all six comparisons."""
from tape import *
CANDIDATES=['joint','local_waves','states','local_revision','local_constant','local_activity']
def choose():
    evidence={};all_choices=[]
    origin=sha(ROOT/'layers_archive.json')
    assert get(ROOT/'layers_archive.json')['code']==sha(ROOT/'layers_source.py')
    for n in CANDIDATES:
        path=ROOT/(n+'_validation.json');v=get(path)
        assert v['code']==sha(ROOT/(n+'_dev.py')) and v['rows']==6214577
        assert v['project']==origin and v['archive']==sha(ROOT/'trajectory_history.json') and v['prior']==sha(ROOT/'trajectory_validation.json')
        if n=='local_activity':assert v['transform']==sha(ROOT/'local_waves_dev.py')
        if n.startswith('local_'):assert v['reduction']==sha(ROOT/'independent_sum.py')
        a,b=v['scores']['2016'],v['scores']['2017']
        ids=[j for j in range(len(v['grid'])) if min(a['halves'][j],b['segments'][j],b['omit'][j])>0]
        j=max(ids,key=lambda h:b['segments'][h],default=None)
        assert ids==v['eligible'] and j==v['winner']
        evidence[n]=dict(digest=sha(path),total=len(v['grid']),qualified=len(ids),best=j)
        if j is not None:
            all_choices.append(dict(name=n,rule=v['grid'][j],criterion=b['segments'][j],minimum_2016=a['halves'][j],
                 minimum_leave_one_out=b['omit'][j],control=b['scores'][2][0][0],pooled=b['scores'][2][0][j+1]))
    return dict(code=sha(Path(__file__)),evidence=evidence,chosen=max(all_choices,key=lambda d:d['criterion']),eligible=all_choices)
if __name__=='__main__':
    s=choose();lock(ROOT/'independent_selection.json',s)
    print(s['eligible'])


