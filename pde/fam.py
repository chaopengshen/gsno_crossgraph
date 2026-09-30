import re, torch, glob, os
fam = {}
for f in glob.glob("NSE_data_15g/*.pt"):
    d = torch.load(f, weights_only=False); m = d["metadata"]
    fam[os.path.basename(f)[4:-3]] = (m["forcing_amp"], m["n_sample"])
logs = {"5g":"fser200_54575197_0.out","6g":"fser200_54575197_1.out","7g":"fser200_54575197_2.out",
        "9g":"fser200_54575197_3.out","11gA":"sep11gA_54457569.out","11gB":"sep11gB_54457571.out",
        "12g":"sep12g_nopos_54441151.out","15g":"sep15g_nopos_54466461.out"}
print("pool   nA(amp5)  nB(amp1)  windows   Family-B members")
for k, f in logs.items():
    try:
        line = [l for l in open(f) if l.startswith("Train:")][0]
    except Exception:
        print(k, "(log missing)"); continue
    geos = re.findall(r"'([^']+)'", line)
    A = [g for g in geos if fam.get(g, (5.0, 50))[0] == 5.0]
    B = [g for g in geos if fam.get(g, (5.0, 50))[0] == 1.0]
    w = sum(fam.get(g, (5.0, 50))[1] for g in geos)
    print(f"{k:6s} {len(A):<9d} {len(B):<9d} {w:<9d} {','.join(B) if B else '-'}")
