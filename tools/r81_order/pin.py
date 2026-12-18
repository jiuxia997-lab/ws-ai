"""Also pin in-place deck observations, including Reveal without a move."""
from replay import *
import run
initial=read(x/'plan.json')
native_command=gate.StrictEffects.command
native_play=Witness.play
native_validate=Witness.validate

def play(self,mode,seed):
    self.reads=[]
    def command(fx,i):
        if not self.done:
            frame=sys._getframe(1).f_locals
            line,ctx=frame['line'],frame['ctx']
            cmd,*args=line.split()
            targets=[]
            if cmd in ('TargetTop','TargetBottom') and args and 'deck' in args[0].lower():
                cards=fx.owned_cards(ctx.owner,args[0])
                n=int(args[1]) if len(args)>1 and args[1].isdigit() else len(cards)
                targets=(cards[-n:] if cmd=='TargetTop' else cards[:n]) if n else []
            elif cmd in ('Reveal','RevealTargets','View','Reorder','EndPeek'):
                targets=list(ctx.targets)
            elif cmd in ('SearchLocationForTargets','OpponentSearchLocationForTargets') and args and 'deck' in args[0].lower():
                targets=[c for pl in fx.gs.players for c in pl.deck.cards]
            if targets:
                self.reads.append([len(self.log),len(fx.gs.moves),cmd,[c.uid for c in targets]])
        return native_command(fx,i)
    gate.StrictEffects.command=command
    try:return native_play(self,mode,seed)
    finally:gate.StrictEffects.command=native_command

def validate(self,eng,rows):
    native_validate(self,eng,rows)
    if self.plan is None:
        self.witness['observations']=self.reads
        for spec in self.witness['sides']:
            known={uid for tick,_,_,ls in self.reads if tick>spec['index'] for uid in ls}
            spec['free']=[uid for uid in spec['free'] if uid not in known]
            spec['locked']=[uid for uid in spec['deck'] if uid not in spec['free']]
    else:
        assert self.plan['observations']==self.reads

Witness.play=play
Witness.validate=validate

def redo(args):
    run.x=x/'corrected'
    receipts.x=run.x
    return run.paired(args)

if __name__=='__main__':
    assert __debug__ and sha(Path(__file__).with_name('replay.py'))==initial['runner']
    logs=list(map(json.loads,(old/'index.jsonl').read_bytes().splitlines()))
    with ProcessPoolExecutor(12,initializer=prepare) as pool:
        cs=list(pool.map(control,[(i,j,logs[i]) for i,j in enumerate(base['jobs'])]))
        changed=[]
        for i,(a,b) in enumerate(zip(initial['controls'],cs,strict=True)):
            assert a['requests']==b['requests'] and a['log']==b['log']
            if a['sides']!=b['sides']:changed.append(i)
        fixed=x/'corrected'
        fixed.mkdir()
        (fixed/'raw').mkdir()
        plan=dict(initial,controls=cs,changed=changed,correction=sha(Path(__file__)))
        with (fixed/'plan.json').open('x') as f:json.dump(plan,f,indent=2)
        print('changed',changed,flush=True)
        jobs=[(j,cs[i],i,n) for n in range(16) for i,j in enumerate(plan['jobs']) if i in changed]
        with (fixed/'index.jsonl').open('x') as f:
            for q in pool.map(redo,jobs):print(json.dumps(q),file=f,flush=True)
