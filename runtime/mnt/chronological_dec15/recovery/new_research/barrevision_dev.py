"""One previously nominated rule, frozen before opening any new test performance."""
from lagpartial_dev import design as full,context,INPUTS as previous
from afterpeer_core import *
INPUTS=previous+['lagpartial_dev.py','lagbar_decision.json','rangepeer_priority.json']
WORK=Path('/tmp/dec16_barrevision_dev')
decision=get(ROOT/'lagbar_decision.json')
assert decision['family']=='lagpartial' and decision['choice']==163
assert decision['rule']==['diff',0,3.,'mix',15]
D=6;GROUPS={'diff':range(D)}
GRID=[tuple(decision['rule'])]
def design(k,c,p,u,env):return full(k,c,p,u,env)[:,12:18].copy()
if __name__=='__main__':run(sys.modules[__name__])

