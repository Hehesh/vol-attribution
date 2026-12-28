"""Write outputs/tables/make_weekly_tables/WEEKLY_TABLES.md from the saved results of the weekly extension."""
import contextlib
import io
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = str(ROOT / "outputs/weekly") + "/"


def tables():
    def md(header, rows):
        print("| "+" | ".join(header)+" |"); print("|"+"|".join("---" for _ in header)+"|")
        for r in rows: print("| "+" | ".join(str(x) for x in r)+" |")
        print()
    pl=pd.read_csv(A+"windows/policy_losses.csv").set_index(["tag","policy"])
    def L(tag,pol,col="mean_qlike_all_test"): return pl.loc[(tag,pol),col]
    print("### windows weekly total S7+L (all 265 test weeks)")
    rows=[]
    for m in ("HAR","XGBoost"):
        for s,i,label in (("S7","rv","past volatility"),("L","rv","past volatility, expanding from 2003"),("S7","vix9d","+ VIX9D"),("S7","iv7","+ ATM IV7")):
            t=f"weekly_total_{s}_{i}_{m}"
            pols=["expanding","roll208","roll104","roll52","adaptive","combination"]
            vals=[f"{L(t,p):.3f}" for p in pols]
            if s=="L": vals=[vals[0]]+["same as above"]+["-"]*(len(pols)-2)
            rows.append([m,label,*vals])
    md(["Model","Inputs","Expanding","208 wk","104 wk","52 wk","Adaptive","Combination"],rows)
    print("### windows session")
    rows=[]
    for m in ("HAR","XGBoost"):
        for s,i,label in (("S7","rv","past volatility"),("L","rv","from 2003"),("S7","vix9d","+ VIX9D"),("S7","iv7","+ ATM IV7")):
            t=f"weekly_session_{s}_{i}_{m}"; rows.append([m,label,*[f"{L(t,p):.3f}" for p in (["expanding"] if s=="L" else ["expanding","roll208","roll104","roll52","adaptive","combination"])]]+(["-"]*5 if s=="L" else []))
    md(["Model","Inputs","Expanding","208 wk","104 wk","52 wk","Adaptive","Combination"],rows)
    print("### S14 total all test weeks")
    rows=[]
    for m in ("HAR","XGBoost"):
        for i,label in (("rv","past volatility"),("vix9d","+ VIX9D"),("iv7","+ ATM IV7"),("iv14","+ ATM IV14")):
            t=f"weekly_total_S14_{i}_{m}"; rows.append([m,label,*[f"{L(t,p):.3f}" for p in ("expanding","roll208","roll104","roll52")],int(pl.loc[(t,"adaptive"),"n_all_test"])])
    md(["Model","Inputs","Expanding","208 wk","104 wk","52 wk","Weeks with adaptive rule"],rows)
    print("### daily windows (common origins)")
    rows=[]
    for v in ("session","total"):
        for m in ("HAR","XGBoost","XGBoost_d2"):
            t=f"daily_{v}_{m}"; mcs=pl.loc[t]; rows.append([v,m,*[f"{L(t,p,'mean_qlike_common'):.4f}" for p in ("expanding","roll1000","roll500","roll250","adaptive","combination")],f"{L(t,'expanding','mean_qlike_common_ex2020'):.4f}"])
    md(["Variance","Model","Expanding","1000","500","250","Adaptive","Combination","Expanding ex-2020"],rows)
    p1=pd.read_csv(A+"analysis/p1_substitution.csv")
    print("### P1")
    rows=[]
    for _,r in p1[p1.variance=="total"].iterrows():
        s=p1[(p1.variance=="session")&(p1.model==r.model)&(p1.signal==r.signal)&(p1.window==r.window)].iloc[0]
        rows.append([r.model,r.signal,r.window,f"{r.cost_rv:.4f}",f"{r.cost_signal:.4f}",f"{r.estimate:.4f} [{r.lo:.4f}, {r.hi:.4f}]",f"{r.p_holm:.3f}",f"{r.estimate_smeared:.4f}",f"{s.estimate:.4f}",f"{r.mde:.3f}",r.verdict])
    md(["Model","Signal","Window","Cost, no signal","Cost, signal","S [95%]","Holm p","S, smeared","S, session","MDE","Verdict"],rows)
    p2=pd.read_csv(A+"analysis/p2_advantage_tests.csv"); print("### P2")
    md(["Window","Signal","Gap, no signal","Gap, signal","Change [95%]","Holm p","Verdict"],[[r.policy,r.signal,f"{r.gap_rv:.4f}",f"{r.gap_signal:.4f}",f"{r.estimate:.4f} [{r.lo:.4f}, {r.hi:.4f}]",f"{r.p_holm:.3f}",r.verdict] for _,r in p2[p2.variance=="total"].iterrows()])
    lv=pd.read_csv(A+"analysis/p2_advantage_levels.csv"); print("### P2 levels")
    md(["Window","Inputs","Gap [95%]","Low VIX","Mid","High VIX","Before 2020-03","From 2020-03","Gap without top 5% weeks"],[[r.policy,r["info"],f"{r.estimate:.3f} [{r.lo:.3f}, {r.hi:.3f}]",f"{r.low_vix:.3f}",f"{r.mid_vix:.3f}",f"{r.high_vix:.3f}",f"{r.before_2020_03:.3f}",f"{r.from_2020_03:.3f}",f"{r.mean_without_top5pct_weeks:.3f}"] for _,r in lv[lv.variance=="total"].iterrows()])
    p3=pd.read_csv(A+"analysis/p3_old_crises.csv"); print("### P3")
    md(["Variance","Model","Signal","V: value of 2003-10 [95%]","Loss, RV from 2003","Loss, signal from 2011","R [95%]","R, high-VIX weeks","Holm p"],[[r.variance,r.model,r.signal,f"{r.V_history:.4f} [{r.V_lo:.4f}, {r.V_hi:.4f}]",f"{r.loss_rv_from2003:.4f}",f"{r.loss_signal_from2011:.4f}",f"{r.estimate:.4f} [{r.lo:.4f}, {r.hi:.4f}]",f"{r.R_high_vix:.4f}","-" if pd.isna(r.p_holm) else f"{r.p_holm:.3f}"] for _,r in p3.iterrows()])
    p4=pd.read_csv(A+"analysis/p4a_regime.csv"); print("### P4a")
    md(["Variance","Model","Signal","E, no signal (flag)","E, signal (flag)","D [95%]","Holm p","Verdict"],[[r.variance,r.model,r.signal,f"{r.E_rv:.3f} ({'yes' if r.E_rv_flag_cell else 'no'})",f"{r.E_signal:.3f} ({'yes' if r.E_signal_flag_cell else 'no'})",f"{r.estimate:.3f} [{r.lo:.3f}, {r.hi:.3f}]","-" if pd.isna(r.p_holm) else f"{r.p_holm:.3f}","-" if pd.isna(r.verdict) else r.verdict] for _,r in p4.iterrows()])
    s=pd.read_csv(A+"regimes/summary.csv"); print("### regime table total HAR/XGB")
    rows=[]
    for arm,label in (("weekly_total_S7_rv","S7, past volatility"),("weekly_total_S7_vix9d","S7, + VIX9D"),("weekly_total_S7_iv7","S7, + IV7"),("weekly_total_L_rv","L (from 2003), past volatility"),("weekly_total_S14_rv","S14, past volatility"),("weekly_total_S14_vix9d","S14, + VIX9D"),("weekly_total_S14_iv7","S14, + IV7"),("weekly_total_S14_iv14","S14, + IV14"),("daily_total","daily, total variance")):
        for m in ("HAR","XGBoost"):
            cells=[]
            for v in ("all test rows","in-range rows","excluding 2020"):
                r=s[(s.arm==arm)&(s.model_spec==m)&(s.variant==v)].iloc[0]
                flag="family" if r.flag_family else ("cell" if r.flag_cell else "no")
                cells.append(f"{r.top_effect_on_top_days:.3f} / {r.null_q95:.3f} ({flag})")
            rows.append([label,m,*cells])
    md(["Arm","Model","All test rows: effect / null q95 (flag)","In range","Excluding 2020"],rows)
    pc=pd.read_csv(A+"analysis/p4b_block_credit.csv"); print("### P4b")
    md(["Variance","Model","Signal","Credit, no signal","Credit, signal","Difference [95%]","Holm p"],[[r.variance,r.model,r.signal,f"{r.credit_rv:.3f}",f"{r.credit_signal:.3f}",f"{r.estimate:.3f} [{r.lo:.3f}, {r.hi:.3f}]","-" if pd.isna(r.p_holm) else f"{r.p_holm:.3f}"] for _,r in pc[pc.method=="Shapley"].iterrows()])
    ag=pd.read_csv(A+"analysis/p4c_agreement.csv"); print("### P4c")
    md(["Variance","Model","Signal","Rank corr","Reliability none / signal","Adjusted [95%]"],[[r.variance,r.model,r.signal,f"{r.cross_rank_corr:.2f}",f"{r.reliability_rv:.2f} / {r.reliability_signal:.2f}",f"{r.disattenuated:.2f} [{r.lo:.2f}, {r.hi:.2f}]"] for _,r in ag.iterrows()])
    cr=pd.read_csv(A+"blocks_analysis/all_criteria.csv"); pr=pd.read_csv(A+"blocks_analysis/all_primary.csv")
    print("### block criteria")
    rows=[]
    for arm,label in (("daily_total","Daily, total"),("weekly_total_S7_rv","Weekly S7, past vol"),("weekly_total_S7_vix9d","Weekly S7, + VIX9D"),("weekly_total_S7_iv7","Weekly S7, + IV7"),("weekly_total_L_rv","Weekly L, past vol"),("weekly_total_S7_rv_w13","13-wk windows, past vol"),("weekly_total_S7_vix9d_w13","13-wk windows, + VIX9D"),("weekly_total_S7_iv7_w13","13-wk windows, + IV7")):
        for m in ("HAR","XGBoost"):
            tag=f"{arm}_{m}"
            if arm.endswith("_w13"): tag=f"{arm[:-4]}_{m}_w13"
            if arm=="daily_total": tag=f"daily_total_{m}"
            c=cr[cr.arm==tag].set_index("method"); h=pr[(pr.arm==tag)&(pr.hyp=="H3")&pr.contrast.str.startswith("Shapley")].est.iloc[0]
            rows.append([label,m,f"{c.loc['LOO','fidelity_random']:.2f} / {c.loc['Shapley','fidelity_random']:.2f} / {c.loc['Banzhaf','fidelity_random']:.2f}",f"{c.loc['Shapley','reliability']:.2f} / {c.loc['Banzhaf','reliability']:.2f}",f"{c.loc['LOO','transfer_random']:.2f} / {c.loc['Shapley','transfer_random']:.2f} / {c.loc['Banzhaf','transfer_random']:.2f}",f"{h:.2f}"])
    md(["Arm","Model","Fidelity LOO / Sh / Bz","Reliability Sh / Bz","Transfer LOO / Sh / Bz","H3"],rows)
    sec=pd.read_csv(A+"analysis/secondary_signals.csv"); print("### signals")
    md(["Variance","Sample","Model","A","B","Loss A","Loss B","Loss A minus loss B [95%]","Encompassing coef A / B (se)"],[[r.variance,r["sample"],r.model,r.a,r.b,f"{r.loss_a:.4f}",f"{r.loss_b:.4f}",f"{r.loss_diff_estimate:.4f} [{r.loss_diff_lo:.4f}, {r.loss_diff_hi:.4f}]","-" if pd.isna(r.encompass_coef_a) else f"{r.encompass_coef_a:.2f} ({r.encompass_se_a:.2f}) / {r.encompass_coef_b:.2f} ({r.encompass_se_b:.2f})"] for _,r in sec.iterrows()])
    cov=pd.read_csv(A+"coverage/coverage.csv"); print("### option coverage (dates with a usable expiry)")
    md(["Scope","Period","Dates","IV7","IV14","Both"],[[r.scope,r.year,r.dates,r.iv7,r.iv14,r.both] for _,r in cov.iterrows()])
    ph=pd.read_csv(A+"analysis/posthoc_p1_har.csv"); print("### unregistered checks on P1, HAR, total variance")
    md(["Signal","Window","Smeared","S [95%]","Without 2020","Without top 13 weeks"],[[r.signal,r.window,r.smeared,f"{r.estimate:.4f} [{r.lo:.4f}, {r.hi:.4f}]",f"{r.mean_ex2020:.4f}",f"{r.mean_without_top13:.4f}"] for _,r in ph[ph.variance=="total"].iterrows()])
    mc=pd.read_csv(A+"analysis/posthoc_model_comparisons.csv"); print("### unregistered model comparisons")
    md(["Arm","Quantity","Days","HAR","XGBoost","Estimate [95%]","p"],[[r.arm,r.quantity,r.days,f"{r.har:.4f}",f"{r.xgb:.4f}",f"{r.estimate:.4f} [{r.lo:.4f}, {r.hi:.4f}]",f"{r.p:.3f}"] for _,r in mc.iterrows()])
    px=pd.read_csv(A+"analysis/posthoc_p4a_ex2020.csv"); print("### P4a without 2020 (unregistered contrast)")
    md(["Variance","Model","Signal","E, no signal","E, signal","D [95%]"],[[r.variance,r.model,r.signal,f"{r.E_rv:.3f}",f"{r.E_signal:.3f}",f"{r.estimate:.3f} [{r.lo:.3f}, {r.hi:.3f}]"] for _,r in px.iterrows()])


def main():
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        tables()
    header = ("# Weekly extension: full tables\n\nGenerated by `scripts/make_weekly_tables.py` from `outputs/weekly/`. "
              "Losses are mean QLIKE (lower is better).\n\n")
    out = ROOT / "outputs/tables/make_weekly_tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "WEEKLY_TABLES.md").write_text(header + buffer.getvalue().rstrip() + "\n")
    print(f"wrote {out.relative_to(ROOT)}/WEEKLY_TABLES.md")


if __name__ == "__main__":
    main()
