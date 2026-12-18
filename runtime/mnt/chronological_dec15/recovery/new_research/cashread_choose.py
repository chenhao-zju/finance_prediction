"""Re-derive the locked two-year choice from historical fold scores."""
from tape import *
CANDIDATES=['revisionnet','netpath','netmarket','notional','cashtrade','cashpath']
def choose():
    evidence={};eligible=[]
    a=get(ROOT/'riskwise_history.json')
    assert a['code']==sha(ROOT/'riskwise_history.py') and a['prior']==sha(ROOT/'riskwise_selection.json')
    for n in CANDIDATES:
        path=ROOT/(n+'_validation.json');v=get(path)
        assert v['code']==sha(ROOT/(n+'_dev.py')) and v['rows']==6214577
        if n in CANDIDATES[:3]:
            assert v['common']==sha(ROOT/'overlap_core.py') and v['moments']==sha(ROOT/'weighted_core.py') and v['network']==sha(ROOT/'trajectory_archive.json') and v['source']==sha(ROOT/'frontier_dev.py') and v['validation']==sha(ROOT/'innovation_dev.py') and v['reduction']==sha(ROOT/'independent_sum.py')
        else:
            assert v['common']==sha(ROOT/'weighted_core.py') and v['engine']==sha(ROOT/'cashgrid_core.py') and v['feature']==sha(ROOT/'cashgrid_source.py')
            assert v['cash']==sha(ROOT/'cashgrid_archive.json') and v['source']==sha(ROOT/'frontier_dev.py')
            assert v['validation']==sha(ROOT/'innovation_dev.py') and v['reduction']==sha(ROOT/'independent_sum.py')
        assert v['archive']==sha(ROOT/'riskwise_history.json')
        for yr in ('2016','2017'):
            f=v['scores'][yr];z=np.array(f['scores']);np.testing.assert_allclose(z[:,:,0],a['scores'][yr],atol=1.e-11)
            d=z[:,:,1:]-z[:,:,:1]
            np.testing.assert_array_equal(f['segments'],d.min((0,1)))
            np.testing.assert_array_equal(f['halves'],d[:2,0].min(0))
        early,late=(v['scores'][y] for y in ['2016','2017'])
        ids=[j for j in range(len(v['grid'])) if min(early['halves'][j],late['segments'][j],late['omit'][j])>0.]
        j=max(ids,key=lambda h:late['segments'][h],default=None)
        assert ids==v['eligible'] and j==v['winner']
        evidence[n]=dict(digest=sha(path),total=len(v['grid']),qualified=len(ids),best=j)
        if j is not None:
            eligible.append(dict(name=n,rule=v['grid'][j],criterion=late['segments'][j],minimum_2016=early['halves'][j],
                 minimum_leave_one_out=late['omit'][j],control=late['scores'][2][0][0],pooled=late['scores'][2][0][j+1]))
    return dict(code=sha(Path(__file__)),evidence=evidence,chosen=max(eligible,key=lambda d:d['criterion'],default=None),eligible=eligible)
if __name__=='__main__':
    s=choose();lock(ROOT/'cashread_selection.json',s)
    print(s['eligible'])
