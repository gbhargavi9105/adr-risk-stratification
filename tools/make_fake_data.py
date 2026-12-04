# TEST ONLY: makes fake FAERS-shaped files in data/raw/ascii so you can test the code. Delete them before using real data.
import numpy as np, pandas as pd, os
rng=np.random.default_rng(0); n=20000
os.makedirs("data/raw/ascii",exist_ok=True)
ids=np.arange(1,n+1)
age=rng.integers(1,95,n)
demo=pd.DataFrame({"primaryid":ids*10+1,"caseid":ids,"caseversion":1,"age":age,"age_cod":"YR","sex":rng.choice(["M","F","UNK"],n),
 "wt":rng.integers(30,120,n),"wt_cod":"KG","occp_cod":rng.choice(["MD","CN","PH","OT"],n),"occr_country":rng.choice(["US","GB","DE","IN","JP"],n)})
# duplicate version rows
dup=demo.sample(500,random_state=1).copy(); dup["caseversion"]=2; dup["primaryid"]=dup["caseid"]*10+2
demo=pd.concat([demo,dup])
nd=rng.integers(1,8,n)
rows=[]
for i,k in zip(ids,nd):
    for j in range(k):
        rows.append((i*10+1,"PS" if j==0 else "C",rng.choice(["ASPIRIN","WARFARIN","METFORMIN","X"+str(rng.integers(0,60))]),"ORAL"))
drug=pd.DataFrame(rows,columns=["primaryid","role_cod","drugname","route"])
reac=pd.DataFrame({"primaryid":np.repeat(ids*10+1,2),"pt":"NAUSEA"})
p=1/(1+np.exp(-(age-60)/20-0.2*(nd-3)))
sev=rng.random(n)<p
outc=pd.DataFrame({"primaryid":ids[sev]*10+1,"outc_cod":rng.choice(["HO","DE","LT","OT"],sev.sum())})
for name,d in [("DEMO24Q1",demo),("DRUG24Q1",drug),("REAC24Q1",reac),("OUTC24Q1",outc)]:
    d.to_csv(f"data/raw/ascii/{name}.txt",sep="$",index=False)
