# Check: under the papers' recursion rules, every face triangle of a parent cell
# splits into 3 corner triangles that are faces of same-kind children and 1 middle
# triangle that is a face of an other-kind child.
from fractions import Fraction as F
from itertools import combinations
def mid(a,b): return tuple((x+y)/2 for x,y in zip(a,b))
def d2(a,b): return sum((x-y)**2 for x,y in zip(a,b))
def faces_of_tet(t): return [frozenset(f) for f in combinations(t,3)]
def faces_of_octa(o):
    return [frozenset(f) for f in combinations(o,3) if all(d2(a,b)==d2(f[0],f[1]) and d2(a,b)<max(d2(x,y) for x in o for y in o) for a,b in combinations(f,2))]
P=lambda *v: tuple(F(x) for x in v)
tetA=[P(2,2,2),P(2,-2,-2),P(-2,2,-2),P(-2,-2,2)]           # IMM.TetraOctaRecursion.tetraA
core=[P(2,0,0),P(-2,0,0),P(0,2,0),P(0,-2,0),P(0,0,2),P(0,0,-2)]  # IMM.TetraOctaRecursion.core
def split(f):
    a,b,c=f
    return [frozenset({a,mid(a,b),mid(a,c)}),frozenset({b,mid(b,a),mid(b,c)}),frozenset({c,mid(c,a),mid(c,b)})], frozenset({mid(a,b),mid(b,c),mid(c,a)})
# tetra rule: 4 corner tets + core (edge midpoints)
tet_children=[[v]+[mid(v,u) for u in tetA if u!=v] for v in tetA]
tet_core=[mid(a,b) for a,b in combinations(tetA,2)]
assert set(tet_core)==set(core)
ok=True
for f in faces_of_tet(tetA):
    corners,m=split(sorted(f))
    ok&=all(any(c in faces_of_tet(ch) for ch in tet_children) for c in corners)
    ok&=m in faces_of_octa(tet_core)
print("tet faces: 3 tet corners + 1 core middle:",ok)
# octa rule: 6 half octas at vertices + 8 tets at faces
O=P(0,0,0); fo=faces_of_octa(core); assert len(fo)==8
oct_children=[[v,O]+[mid(v,u) for u in core if d2(u,v)==8] for v in core]
tet_children=[[mid(a,b) for a,b in combinations(sorted(f),2)]+[O] for f in fo]
for ch in oct_children: assert len(faces_of_octa(ch))==8
for ch in tet_children: assert len({d2(a,b) for a,b in combinations(ch,2)})==1
ok=True
for f in fo:
    corners,m=split(sorted(f))
    ok&=all(any(c in faces_of_octa(ch) for ch in oct_children) for c in corners)
    ok&=any(m in faces_of_tet(ch) for ch in tet_children)
print("core faces: 3 core corners + 1 tet middle:",ok)
# volumes
def six(a,b,c,d):
    u,v,w=[tuple(x-y for x,y in zip(p,a)) for p in (b,c,d)]
    return abs(u[0]*(v[1]*w[2]-v[2]*w[1])-u[1]*(v[0]*w[2]-v[2]*w[0])+u[2]*(v[0]*w[1]-v[1]*w[0]))
print("child scale = 1/2:", d2(*tet_children[0][:2])*4==d2(core[0],core[2]))
