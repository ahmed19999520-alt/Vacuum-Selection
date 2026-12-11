exec(open('Run_LANDSCAPE.py').read().split("# ---------------------------------------------------------------- figures")[0])
print("vac nflux", sorted(NF[vac_idx].tolist()), "max", NF[vac_idx].max())
print("n vac on shell", int(np.sum(NF[vac_idx]==TAD)))
# condition number of J at benchmark and random points
cs=[]
for s in starts[:100]:
    out,J=net.jac((s/8.0)[None,:]); Jn=np.cosh(out[0])[:,None]*J[0]/8.0
    sv=np.linalg.svd(Jn,compute_uv=False); cs.append(sv[0]/sv[-1])
print("cond J median", np.median(cs), "max", np.max(cs))
out,J=net.jac((NSTAR/8.0)[None,:].astype(float)); Jn=np.cosh(out[0])[:,None]*J[0]/8.0
sv=np.linalg.svd(Jn,compute_uv=False); print("benchmark sv", sv, "cond", sv[0]/sv[-1])
for eta in [1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2]:
    fin=[];Ls=[]
    for s in starts[:60]:
        n,p=run_search(s,"gd",iters=80,eta_gd=eta); fin.append(n); Ls.append(p[-1])
    hits=sum(tuple(lattice_round(n)) in _key for n in fin)
    print("gd eta",eta,"hits",hits,"/60 median L",np.median(Ls))
# gd with more iterations at best eta
for eta in [1e-4,3e-4]:
    fin=[]
    for s in starts[:60]:
        n,p=run_search(s,"gd",iters=2000,eta_gd=eta); fin.append(n)
    print("gd 2000 it eta",eta,"hits",sum(tuple(lattice_round(n)) in _key for n in fin),"/60")
