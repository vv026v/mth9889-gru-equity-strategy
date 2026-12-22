"""Run the pre-specified vv_tmp history and simple-allocation studies.

No original results, notebook or deck is overwritten. See docs/WINDOW_ALLOCATION_STUDY_PLAN.md.
"""
from pathlib import Path
from dataclasses import replace
import argparse
import importlib.metadata
import json
import platform
import sys
import time
import subprocess
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from equity.config import Config
from equity.data import load_panel, make_sequences, training_dates
from equity.ablation import residual_scales
from equity.experiment import (train_and_predict, chronological_split, backtest, summarize,
                               significance_family)
from equity.models import AlphaNet
from equity.signals import rank_ic_by_date, ic_summary
from equity.simple_allocation import RULES

BASE = "057b532dca0d88cbf23c5463dbdc16099ae73a44"
PRIMARY = ["ml_ensemble", "mlp_ens", "gru_12w_ens"]
LABELS = {"ml_ensemble": "ML ensemble", "mlp_ens": "MLP", "gru_12w_ens": "GRU 12w",
          "gru_ml_blend": "GRU + ML", "equal_weight": "Equal weight",
          "min_variance": "Min variance", "market_benchmark": "Market"}
RULE_LABELS = {"mean_variance": "Mean-variance", "rank_proportional": "Rank proportional",
               "shifted_score_proportional": "Shifted score"}


def environment(config):
    return {"base_commit": BASE, "study_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "platform": platform.platform(), "python": platform.python_version(),
        "blas_openmp_thread_limit": 2,
        "packages": {p: importlib.metadata.version(p) for p in
                     ["numpy", "pandas", "scipy", "torch", "scikit-learn", "xgboost", "cvxpy", "pyarrow"]},
        "config": config.to_dict(), "exploratory_known_test_period": True}


def test_indices(panel, cfg):
    return np.flatnonzero((panel.dates >= cfg.test_start) & (panel.dates <= cfg.test_end)
                          & ~panel.exit_dates.isna())


def save_predictions(preds, panel, ids, path):
    data, stats = [], []
    for name, arr in preds.items():
        ii, jj = np.nonzero(np.isfinite(arr))
        frame = pd.DataFrame({"model": name, "signal_date": panel.dates[ids[ii]],
                              "ticker": np.asarray(panel.tickers)[jj], "prediction": arr[ii, jj],
                              "target": panel.y[ids[ii], jj]})
        data.append(frame)
        ic = rank_ic_by_date(frame.prediction, frame.target, frame.signal_date)
        stats.append({"model": name, **ic_summary(ic)})
    pd.concat(data).to_csv(path / "predictions.csv.gz", index=False)
    pd.DataFrame(stats).to_csv(path / "signal_metrics.csv", index=False)


def split_metrics(bt):
    out = []
    for period, mask in [("before_2020", bt.signal_date.dt.year < 2020),
                         ("2020", bt.signal_date.dt.year >= 2020)]:
        if mask.any():
            tab = summarize(bt.loc[mask]).reset_index(); tab["period"] = period; out.append(tab)
    return pd.concat(out, ignore_index=True)


def history_audit(panel, ids, cfg):
    out = []
    for step, t in enumerate(ids):
        if step % cfg.refit_weeks:
            continue
        available = training_dates(panel, t, cfg)
        train, val = chronological_split(panel, available, cfg.validation_weeks)
        assert len(val) == cfg.validation_weeks
        assert (panel.exit_dates[available] <= panel.dates[t]).all()
        assert (panel.exit_dates[train] <= panel.dates[val[0]]).all()
        out.append({"refit_date": panel.dates[t], "requested_weeks": cfg.train_weeks,
                    "actual_matured_weeks": len(available), "initial_train_weeks": len(train),
                    "validation_weeks": len(val), "purged_weeks": len(available)-len(train)-len(val),
                    "first_matured_signal": panel.dates[available[0]],
                    "last_label_exit": panel.exit_dates[available].max()})
    return pd.DataFrame(out)


def comparison_frames(bts, key, alternatives, baseline, model):
    frames = []
    for value in [baseline] + list(alternatives):
        g = bts[(bts[key] == value) & (bts.strategy == model)].copy()
        g = g.sort_values("signal_date").reset_index(drop=True)
        g["strategy"] = str(value); frames.append(g)
    base_dates = frames[0].signal_date.to_numpy()
    for g in frames[1:]:
        np.testing.assert_array_equal(g.signal_date.to_numpy(), base_dates)
    return pd.concat(frames, ignore_index=True)


def paired_families(bts, key, alternatives, baseline, cfg):
    from equity.metrics import holm_adjust
    tabs=[]
    for model in PRIMARY:
        frame=comparison_frames(bts,key,alternatives,baseline,model)
        family="Primary GRU comparisons" if model=="gru_12w_ens" else "Secondary MLP and ML comparisons"
        tab=significance_family(frame,[str(x) for x in alternatives],str(baseline),cfg,family)
        tab["model"]=model;tabs.append(tab)
    out=pd.concat(tabs,ignore_index=True)
    for family, idx in out.groupby("family").groups.items():
        out.loc[idx,"holm_p_value"]=holm_adjust(out.loc[idx,"mean_p_value"])
    return out


def benchmark_tests(bts, key, cfg):
    from equity.metrics import holm_adjust
    tabs=[]
    for group,g in bts.groupby(key):
        for baseline in ["equal_weight","min_variance"]:
            tab=significance_family(g,PRIMARY,baseline,cfg,f"Benchmark {baseline}")
            tab[key]=group;tabs.append(tab)
    out=pd.concat(tabs,ignore_index=True)
    # Every model-setting comparison against each benchmark counts in its family.
    for fam,idx in out.groupby("family").groups.items():
        out.loc[idx,"holm_p_value"]=holm_adjust(out.loc[idx,"mean_p_value"])
    return out


def format_perf(tab):
    out=tab.copy()
    for col in ["CAGR","Max Drawdown","Win Rate","Avg Turnover","Annual Volatility"]:
        if col in out: out[col]=out[col].map(lambda x:f"{x:.2%}")
    for col in ["Sharpe","Sortino","Calmar","Names Held","EqualWeight Overlap"]:
        if col in out: out[col]=out[col].map(lambda x:f"{x:.3f}")
    return out.to_markdown(index=False)


def format_significance(tab):
    out=tab[["model","strategy","annual_mean_difference","mean_ci_low","mean_ci_high","holm_p_value"]].copy()
    for col in ["annual_mean_difference","mean_ci_low","mean_ci_high"]:
        out[col]=out[col].map(lambda x:f"{100*x:+.2f} pp")
    out["holm_p_value"]=out.holm_p_value.map(lambda x:f"{x:.3f}")
    return out.to_markdown(index=False)


def run_histories(panel, ids, cfg, out):
    out.mkdir(exist_ok=True,parents=True)
    _, common=make_sequences(panel,26)
    scales=residual_scales(panel,replace(cfg,train_weeks=156),ids,common)
    pd.DataFrame({"signal_date":panel.dates[ids],"weekly_residual_scale":scales,
                  "calibration_history_weeks":156}).to_csv(out/"shared_calibration.csv",index=False)
    parts=[]; performances=[]; subperiods=[]; audits=[]
    for weeks in (156,52,260):
        c=replace(cfg,train_weeks=weeks);dest=out/f"history_{weeks}w";dest.mkdir(exist_ok=True)
        audit=history_audit(panel,ids,c);audit.to_csv(dest/"history_window_audit.csv",index=False);audits.append(audit)
        config_path=dest/"config.json"
        config_path.write_text(json.dumps(c.to_dict(),indent=2))
        if (dest/"complete.json").exists():
            print(f"Reusing complete study output: {dest}",flush=True)
            bt=pd.read_csv(dest/"backtest.csv.gz",parse_dates=["signal_date"])
            perf=pd.read_csv(dest/"performance.csv")
        else:
            fit_configs=[(f"mlp_seed{s}",1,s,"mlp") for s in c.seeds]
            fit_configs += [(f"gru_12w_seed{s}",12,s,"gru") for s in c.seeds]
            checkpoints=ROOT/"checkpoints"/"history_study"/f"history_{weeks}w";checkpoints.mkdir(exist_ok=True,parents=True)
            print(f"\nHISTORY {weeks} weeks; {len(ids)} held-out weeks; same 26-week validation",flush=True)
            preds,own_scales,_,logs,curves,timing=train_and_predict(
                panel,c,ids,dest,checkpoints,minimum_train_weeks=20,fit_configs=fit_configs)
            pd.DataFrame(curves).to_csv(dest/"learning_curves.csv",index=False)
            pd.DataFrame({"signal_date":panel.dates[ids],"model_window_scale_not_used":own_scales,
                          "fixed_156w_scale_used":scales}).to_csv(dest/"calibration_audit.csv",index=False)
            traded=PRIMARY+["gru_ml_blend"]+[f"gru_12w_seed{s}" for s in c.seeds]
            bt,weights,profiles,risk=backtest(panel,ids,preds,scales,c,traded,record_weights=True)
            perf=summarize(bt,profiles).reset_index()
            bt.to_csv(dest/"backtest.csv.gz",index=False);perf.to_csv(dest/"performance.csv",index=False)
            weights.to_csv(dest/"weights.csv.gz",index=False);risk.to_csv(dest/"risk_audit.csv",index=False)
            save_predictions(preds,panel,ids,dest)
            (dest/"complete.json").write_text(json.dumps({"weeks":weeks,"test_weeks":len(ids),"base":BASE}))
        bt["history_weeks"]=weeks;perf["history_weeks"]=weeks
        sub=split_metrics(bt);sub["history_weeks"]=weeks
        parts.append(bt);performances.append(perf);subperiods.append(sub)
    allbt=pd.concat(parts,ignore_index=True);allperf=pd.concat(performances,ignore_index=True)
    # Allocation controls must reproduce across history variants: no hidden universe/risk changes.
    for name in ["equal_weight","min_variance","market_benchmark"]:
        arrays=[b.loc[b.strategy==name,"return"].to_numpy() for b in parts]
        for a in arrays[1:]:np.testing.assert_allclose(a,arrays[0],atol=1e-12,rtol=0)
    allperf.to_csv(out/"performance.csv",index=False)
    subs=pd.concat(subperiods,ignore_index=True);subs.to_csv(out/"subperiods.csv",index=False)
    pd.concat(audits,ignore_index=True).to_csv(out/"history_window_audit.csv",index=False)
    sig=paired_families(allbt,"history_weeks",[52,260],156,cfg);sig.to_csv(out/"significance_vs_3y.csv",index=False)
    benchmark_tests(allbt,"history_weeks",cfg).to_csv(out/"significance_vs_benchmarks.csv",index=False)
    # Saved-main comparison is diagnostic only; never used as the statistical control.
    saved=pd.read_csv(ROOT/"results"/"backtest.csv",parse_dates=["signal_date"])
    same=allbt[allbt.history_weeks==156]
    checks=[]
    for name in PRIMARY+["equal_weight","min_variance"]:
        g=same[same.strategy==name].merge(saved[saved.strategy==name],on="signal_date",suffixes=("_rerun","_saved"))
        checks.append({"strategy":name,"dates":len(g),"max_abs_weekly_return_difference":
                       float(np.max(abs(g.return_rerun-g.return_saved)))})
    pd.DataFrame(checks).to_csv(out/"three_year_vs_saved_main.csv",index=False)
    figure_history(allperf,subs,out)
    selected=allperf[allperf.strategy.isin(PRIMARY+["equal_weight","min_variance"])].sort_values(["strategy","history_weeks"])
    report=f"""# 1 / 3 / 5-year training-history experiment (vv_tmp)

Based on main `{BASE[:7]}`; all windows retrained on the same machine. An exploratory sensitivity experiment on a test period already seen, not confirmation on new samples.

## Setup

52 / 156 / 260 are the upper limits of the mature-label window including validation; the validation is a fixed 26 weeks with the original purge, and the first training fit uses 25 / 129 / typically 233 weeks respectively; after choosing the number of epochs the model is retrained on the whole window.
The 5-year group has only 251 weeks at first (keeping the original project's 2014 start) and 260 weeks afterwards. The 12-week GRU input, 3 seeds, 13-week refits and 107 test holding periods stay the same.
The alpha scale uses the 156-week historical residual scale throughout and the covariance stays at 52 weeks, so that training volume and position scale are not changed together. All portfolios are fully invested, long-only, with a 2% stock cap, a 25% sector cap and 10 bps costs.

## Full sample

{format_perf(selected[["history_weeks","strategy","CAGR","Sharpe","Max Drawdown","Avg Turnover","Annual Volatility"]])}

## Versus the 3-year group: training-window control within each model

{format_significance(sig)}

The intervals are item-by-item 95% intervals of the mean weekly return difference times 52, not CAGR differences. The two GRU mean-difference tests form their own Holm family; the four MLP/ML tests form a secondary family.
Sharpe-difference intervals are saved in a CSV. One window must not be declared an advantage just because it has the highest Sharpe.

## 2020 split (exploratory)

{format_perf(subs[subs.strategy.isin(["gru_12w_ens","ml_ensemble","equal_weight"])][["history_weeks","period","strategy","Sharpe","CAGR","Weeks"]].sort_values(["strategy","period","history_weeks"]))}

Periods are split by signal date, and 2020 is part of the test period. The subsamples are short and must not be used to pick a window after the fact.

## Checks and limitations

Equal weight, minimum variance and market returns agree week by week across the three groups (assertion check). All label-maturity and purge dates pass the audit; the full record is in history_window_audit.csv.
Environment versions are in environment.json; numerical differences against the saved main results are in three_year_vs_saved_main.csv. The same-platform 3-year rerun is the statistical control; cross-platform differences are not attributed to history length.
The 1-year window keeps a fixed half-year validation and has few initial fitting samples, a design trade-off; multiple seeds are not extra independent market samples; survivorship bias and repeated analysis of the same test period remain limitations.

![Training windows](training_windows.png)

Reproduce with `python scripts/run_sensitivity_study.py --part histories`. The main results and slides are unchanged.
"""
    (out/"REPORT.md").write_text(report)
    print(selected[["history_weeks","strategy","CAGR","Sharpe"]].to_string(index=False),flush=True)


def figure_history(perf,subs,out):
    fig,ax=plt.subplots(1,2,figsize=(11,4.3))
    for name in PRIMARY:
        g=perf[perf.strategy==name].sort_values("history_weeks")
        ax[0].plot(g.history_weeks/52,g.Sharpe,"o-",label=LABELS[name])
    for name in ["equal_weight","min_variance"]:
        ax[0].axhline(perf[perf.strategy==name].Sharpe.iloc[0],ls="--",label=LABELS[name],alpha=.6)
    for period in ["before_2020","2020"]:
        g=subs[(subs.strategy=="gru_12w_ens")&(subs.period==period)].sort_values("history_weeks")
        ax[1].plot(g.history_weeks/52,g.Sharpe,"o-",label=period)
    for a in ax:a.set_xticks([1,3,5]);a.set_xlabel("Training-history cap (years, includes validation)");a.set_ylabel("Net Sharpe");a.grid(alpha=.2);a.legend(fontsize=8)
    ax[0].set_title("Same test, input length, risk and alpha scale")
    ax[1].set_title("GRU: period breakdown (exploratory)")
    fig.tight_layout();fig.savefig(out/"training_windows.png",dpi=180);plt.close(fig)


def run_allocations(panel,ids,cfg,out):
    out.mkdir(exist_ok=True,parents=True)
    saved=pd.read_csv(ROOT/"results"/"predictions.csv.gz",parse_dates=["signal_date"])
    preds={m:saved[saved.model==m].pivot(index="signal_date",columns="ticker",values="prediction")
           .reindex(index=panel.dates[ids],columns=panel.tickers).to_numpy() for m in PRIMARY}
    audit=pd.read_csv(ROOT/"results"/"timing_audit.csv",parse_dates=["refit_date"])
    scales=np.zeros(len(ids))
    for step,t in enumerate(ids):
        row=audit[audit.refit_date<=panel.dates[t]].iloc[-1];scales[step]=row.weekly_residual_scale
    parts=[];perfs=[];subs=[]
    for name,rule in {"mean_variance":None,**RULES}.items():
        print(f"ALLOCATION {name}: same saved main predictions",flush=True)
        dest=out/name;dest.mkdir(exist_ok=True)
        bt,weights,profiles,risk=backtest(panel,ids,preds,scales,cfg,PRIMARY,record_weights=True,weight_rule=rule)
        # Explicit full-investment and position caps for all realized portfolios.
        sums=weights.groupby(["strategy","signal_date"]).weight.sum()
        np.testing.assert_allclose(sums,1,atol=1e-8,rtol=0)
        assert weights.weight.min()>=-1e-8 and weights.weight.max()<=cfg.max_weight+1e-6
        ref=weights[weights.strategy=="equal_weight"][["signal_date","ticker","weight"]]
        merged=weights.merge(ref,on=["signal_date","ticker"],suffixes=("","_equal"))
        merged["common"]=np.minimum(merged.weight,merged.weight_equal)
        overlap=merged.groupby(["strategy","signal_date"]).common.sum().groupby("strategy").mean()
        perf=summarize(bt,profiles).reset_index();perf["EqualWeight Overlap"]=perf.strategy.map(overlap)
        bt.to_csv(dest/"backtest.csv.gz",index=False);weights.to_csv(dest/"weights.csv.gz",index=False)
        perf.to_csv(dest/"performance.csv",index=False);risk.to_csv(dest/"risk_audit.csv",index=False)
        sub=split_metrics(bt)
        for df in [bt,perf,sub]:df["allocation"]=name
        parts.append(bt);perfs.append(perf);subs.append(sub)
    allbt=pd.concat(parts,ignore_index=True);allperf=pd.concat(perfs,ignore_index=True)
    for bench in ["equal_weight","min_variance","market_benchmark"]:
        reference=parts[0].loc[parts[0].strategy==bench,"return"].to_numpy()
        for b in parts[1:]:np.testing.assert_allclose(b.loc[b.strategy==bench,"return"],reference,atol=1e-12,rtol=0)
    # Verify that the reproduced optimizer is the saved-main portfolio to numerical precision.
    original=pd.read_csv(ROOT/"results"/"backtest.csv",parse_dates=["signal_date"])
    checks=[]
    for m in PRIMARY:
        g=parts[0][parts[0].strategy==m].merge(original[original.strategy==m],on="signal_date",suffixes=("_new","_old"))
        if len(ids) < original[original.strategy==m].shape[0]:
            # A smoke run liquidates early; the main run does not liquidate on that date.
            g=g.iloc[:-1]
        diff=float(np.max(abs(g.return_new-g.return_old)))
        checks.append({"strategy":m,"max_abs_return_difference":diff,"dates":len(g)})
        assert diff<1e-5,(m,diff)
    pd.DataFrame(checks).to_csv(out/"baseline_reproduction.csv",index=False)
    allperf.to_csv(out/"performance.csv",index=False)
    pd.concat(subs,ignore_index=True).to_csv(out/"subperiods.csv",index=False)
    sig=paired_families(allbt,"allocation",list(RULES),"mean_variance",cfg)
    sig.to_csv(out/"significance_vs_mean_variance.csv",index=False)
    benchsig=benchmark_tests(allbt,"allocation",cfg);benchsig.to_csv(out/"significance_vs_benchmarks.csv",index=False)
    shown=allperf[allperf.strategy.isin(PRIMARY+["equal_weight","min_variance"])].copy()
    fig,ax=plt.subplots(1,2,figsize=(11,4.3))
    x=np.arange(3)
    for offset,model in zip([-.24,0,.24],PRIMARY):
        g=allperf[allperf.strategy==model].set_index("allocation").loc[list(RULE_LABELS)]
        ax[0].bar(x+offset,g.Sharpe,.24,label=LABELS[model]);ax[1].bar(x+offset,g["Avg Turnover"]*100,.24,label=LABELS[model])
    ax[0].axhline(allperf[allperf.strategy=="equal_weight"].Sharpe.iloc[0],ls="--",color="black",label="Equal weight")
    for a in ax:a.set_xticks(x,list(RULE_LABELS.values()));a.grid(axis="y",alpha=.2);a.legend(fontsize=8)
    ax[0].set_ylabel("Net Sharpe");ax[1].set_ylabel("Average weekly turnover (%)")
    fig.suptitle("Same main signals, same caps and costs, different allocation rules")
    fig.tight_layout();fig.savefig(out/"allocation_comparison.png",dpi=180);plt.close(fig)
    report=f"""# Simpler allocation rules experiment (vv_tmp)

Based on the saved scores of main `{BASE[:7]}`; nothing was retrained, and no best model was picked from the new training windows.

## Rules

- mean_variance: the original mean-variance rule with the L2 penalty.
- rank_proportional: each week stocks are ranked from 1 to N from low to high and weighted in proportion to rank; ties take the average rank.
- shifted_score_proportional: the standardized, clipped (+/-3) score from the original portfolio code, shifted by +3.01 and weighted proportionally.
- Both simple rules use proportional water-filling to meet full investment, the 2% stock cap and the 25% sector cap, and use neither a covariance objective nor an expected-alpha scale.
- All strategies keep the same stocks, dates, 10 bps costs and drifted-turnover accounting, and the initial build and final liquidation are still charged. Equal weight and zero-alpha minimum variance are the common benchmarks.

## Results

{format_perf(shown[["allocation","strategy","CAGR","Sharpe","Max Drawdown","Avg Turnover","Names Held","EqualWeight Overlap"]])}

## Paired comparison against the original allocation rule

{format_significance(sig)}

The two GRU allocation comparisons form the primary Holm family; the four MLP and ML comparisons form a secondary family. The mean-return difference intervals are item-by-item intervals; Sharpe-difference intervals are in the CSV.
Tests against equal weight and the zero-alpha portfolio are in significance_vs_benchmarks.csv, corrected for each benchmark across all models x rules.

## How to read it

The IC of the same scores is exactly unchanged; the change comes from the conversion of scores to weights. Simple allocation is usually closer to equal weight and holds more stocks; if performance improves, it cannot be attributed directly to stronger predictive ability.
Also check the equal-weight overlap, turnover and the return difference against equal weight; if it is only closer to equal weight, it may mainly have reduced the original concentration risk and trading cost.
The comparison removes the original covariance optimization and the alpha scale together; it is not the pure effect of a single risk-aversion coefficient.
This is still an exploratory experiment on the same known test period; the new rule must not be declared best after the fact just because it has the highest Sharpe.

## Validation

Re-trading with the original optimizer matches the main weekly returns to within 1e-5; the actual difference is in baseline_reproduction.csv. Equal weight, minimum variance and market weekly returns are identical across the three rule sets.
Stock and sector constraints, full investment and time ordering were all checked; the environment is in environment.json.

![Allocation](allocation_comparison.png)

Reproduce with `python scripts/run_sensitivity_study.py --part allocations`. The main results and slides are unchanged.
"""
    (out/"REPORT.md").write_text(report)
    print(shown[["allocation","strategy","CAGR","Sharpe"]].to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--part",choices=["histories","allocations","all"],default="all")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args();cfg=Config();started=time.perf_counter()
    if args.smoke:cfg=replace(cfg,test_end="2018-11-23",max_epochs=2,seeds=(42,),bootstrap_samples=99)
    print("Loading common data and auditing timing...",flush=True)
    panel=load_panel(ROOT/"data",cfg);ids=test_indices(panel,cfg)
    for part,directory,runner in [("histories","results_training_windows",run_histories),
                                   ("allocations","results_simple_allocation",run_allocations)]:
        if args.part in (part,"all"):
            out=ROOT/(directory+("_smoke" if args.smoke else ""));out.mkdir(exist_ok=True)
            (out/"environment.json").write_text(json.dumps(environment(cfg),indent=2))
            runner(panel,ids,cfg,out)
    print(f"Completed {args.part} in {time.perf_counter()-started:.1f}s",flush=True)


if __name__=="__main__":
    # Avoid BLAS oversubscription when the two independent studies run together.
    with threadpool_limits(limits=2):
        main()
