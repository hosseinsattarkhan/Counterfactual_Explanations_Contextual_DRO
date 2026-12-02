"""Independent exact rational checker for the scalar-context, two-scenario DRO
counterfactual certificates. It does not import rational_core.py and uses no floating
point arithmetic: it recomputes the status, distance and attainment from scratch and
validates every label of the claimed partition.
"""
from fractions import Fraction as F

def q(v): return F(str(v))
def score(row,p,r):
    c0,c1=map(q,row)
    z=min(F(1),p+r/2) if c0>=c1 else max(F(0),p-r/2)
    return c1+(c0-c1)*z

def target_at(costs,t,p,r):
    vals=[score(row,p,r) for row in costs]
    return min(range(len(vals)),key=lambda i:(vals[i],i))==t

def roots(costs,r):
    knots=sorted({F(0),F(1),r/2,1-r/2}&set(F(i,1) for i in (0,1)) | {v for v in (r/2,1-r/2) if 0<=v<=1})
    out=set(knots)
    for a in range(len(costs)):
        for j in range(a):
            for l,h in zip(knots,knots[1:]):
                vl=score(costs[a],l,r)-score(costs[j],l,r)
                vh=score(costs[a],h,r)-score(costs[j],h,r)
                if vl*vh<0 or (vl==0 and vh!=0) or (vh==0 and vl!=0):
                    z=l-vl*(h-l)/(vh-vl)
                    if l<=z<=h:out.add(z)
    return sorted(out)

def stable(costs,t,p,r,s):
    a=max(F(0),p-s/2);b=min(F(1),p+s/2)
    pts={a,b}
    pts.update(z for z in roots(costs,r) if a<=z<=b)
    pts=sorted(pts)
    return all(target_at(costs,t,z,r) for z in pts) and all(target_at(costs,t,(x+y)/2,r) for x,y in zip(pts,pts[1:]))

def audit(costs,target,x0,lo,hi,b,w,r,s,cert):
    x0,lo,hi,b,w,r,s=map(q,(x0,lo,hi,b,w,r,s))
    if not lo<=hi or not 0<=r<=2 or not 0<=s<=2 or not 0<=target<len(costs):return False,'invalid inputs'
    # Independent probability partition: all action-switch roots shifted by +-s/2.
    thresholds={F(0),F(1)}
    for z in roots(costs,r):
        thresholds.update(v for v in (z-s/2,z+s/2) if 0<=v<=1)
    # Include clipped prediction's breakpoints and all inverse thresholds.
    xs={lo,hi}
    if w:
        for z in thresholds:
            x=(z-b)/w
            if lo<x<hi:xs.add(x)
    xs=sorted(xs)
    cells=[]
    for i,x in enumerate(xs):
        px=max(F(0),min(F(1),b+w*x))
        cells.append(('point',x,x,stable(costs,target,px,r,s)))
        if i+1<len(xs):
            y=xs[i+1];m=(x+y)/2;pm=max(F(0),min(F(1),b+w*m))
            cells.append(('open',x,y,stable(costs,target,pm,r,s)))
    feas=[c for c in cells if c[3]]
    if not feas: expected=('INFEASIBLE_PROVED',None,False)
    else:
        dist=min(abs(min(max(x0,c[1]),c[2])-x0) for c in feas)
        attained=any(c[3] and ((c[0]=='point' and abs(c[1]-x0)==dist) or (c[0]=='open' and c[1]<x0<c[2] and dist==0)) for c in cells)
        expected=('OPTIMUM' if attained else 'INFIMUM_ONLY',dist,attained)
    observed=(cert.get('status'),cert.get('distance'),cert.get('attained'))
    if observed!=expected:return False,f'expected {expected}, got {observed}'
    # Check each claimed cell against independent stable predicate, and that it is a complete partition.
    part=cert.get('partition')
    if not isinstance(part,list) or not part:return False,'missing partition'
    if part[0][:3]!=('point',lo,lo) or part[-1][:3]!=('point',hi,hi):return False,'partition endpoints'
    if len(part)%2!=1:return False,'partition parity'
    for k,e in enumerate(part):
        if not isinstance(e,tuple) or len(e)!=4 or not isinstance(e[3],bool):return False,'malformed entry'
        kind,l,h,flag=e
        if k%2==0:
            if kind!='point' or l!=h:return False,'bad point'
            p=max(F(0),min(F(1),b+w*l))
            if flag!=stable(costs,target,p,r,s):return False,'incorrect point label'
        else:
            if kind!='open' or not l<h or l!=part[k-1][1] or h!=part[k+1][1]:return False,'bad cell'
            m=(l+h)/2;p=max(F(0),min(F(1),b+w*m))
            if flag!=stable(costs,target,p,r,s):return False,'incorrect midpoint label'
    # Crucial: all independent thresholds must be included among generator boundaries.
    claimed={e[1] for e in part if e[0]=='point'}
    if not set(xs).issubset(claimed):return False,'missing independently derived transition boundary'
    return True,'independent exact oracle and partition verified'
