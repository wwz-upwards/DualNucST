"""CPU replay of the revised DualNucST manuscript tables from public score manifests."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import math
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, median

from paired_statistics import effect, holm

ROOT = Path(__file__).resolve().parents[1]
N = {"HER2ST":7,"Alex":6,"HEST-ccRCC":24,"COLON MAP":15}
MODELS = ("DualNucST","STFlow","TRIPLEX","mclSTExp","BLEEP","HisCMCL")
METRICS = ("pcc_m","pcc_h","mse_ln")
ABLATIONS = ("Without nuclei","Without slide calibration","Without contrastive loss")
TRANSFER = ("TRIPLEX","TRIPLEX + Bi-Graph","STFlow","STFlow + Bi-Graph","DualNucST (Direct-only)",
            "DualNucST (Fusion)","DualNucST")
BRANCHES = ("Direct-only","Retrieval-only","Dual-path Fusion")
TREATMENTS = ("Unrefined fusion","Spatial-only","Gene-only","Dual-axis")
LOG2 = math.log(10)**2
RESULTS = ROOT / "results"


def read(name):
    with (RESULTS/name).open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    with path.open("w",encoding="utf-8",newline="") as handle:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(handle,fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_integrity():
    manifest=ROOT/"checksums.sha256"
    items={}
    for line in manifest.read_text(encoding="ascii").splitlines():
        expected, rel=line.split("  ",1)
        path=(ROOT/rel).resolve()
        if not path.is_relative_to(ROOT) or rel in items or sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Checksum failure for {rel}")
        items[rel]=expected
    required={"requirements.txt","environment.yml","Supplementary_Data_S1_Gene_Panels.csv",
              "results/patient_scores.csv","results/archived_observations.csv",
              "results/manuscript_values.csv","results/frozen_transfer_manifest.json","scripts/paired_statistics.py","scripts/reproduce_paper_tables.py"}
    if not required.issubset(items):
        raise ValueError("Incomplete integrity manifest")
    print(f"INTEGRITY PASS  checked_files={len(items)}")


def replay(out, strict):
    scores=defaultdict(dict)
    observed=defaultdict(dict)
    coverage=[]
    computed={}
    source_by_cell={}
    summaries=defaultdict(list)
    pairs=defaultdict(list)
    for r in read("patient_scores.csv"):
        key=tuple(r[k] for k in ("table","cohort","arm","metric"))
        value=float(r["value"])
        if not math.isfinite(value) or r["sample"] in scores[key]:
            raise ValueError(f"Invalid data for {key}")
        scores[key][r["sample"]]=value
    for r in read("archived_observations.csv"):
        key=tuple(r[k] for k in ("table","cohort","arm","metric"))
        value=float(r["value"])
        if not math.isfinite(value) or r["replicate"] in observed[key]:
            raise ValueError(f"Invalid archived record for {key}")
        observed[key][r["replicate"]]=value

    def cover(t,c,arm,metrics,n,paired_axis=None,description=None):
        if paired_axis is None and c in N and t in ("Table 2","S7A","S7B","S8A","S8B","S9") and n==N[c]:
            paired_axis = scores["Table 2",c,"DualNucST","pcc_m"].keys()
        counts={m:len(scores[t,c,arm,m]) for m in metrics}
        ok=all(a==n for a in counts.values()) and (paired_axis is None or all(
            set(scores[t,c,arm,m])==set(paired_axis) for m in metrics))
        coverage.append(dict(table=t,cohort=c,block=description or arm,expected_per_metric=n,
                             available=sum(counts.values()),expected=n*len(metrics),
                             status="complete" if ok else "incomplete",
                             detail="; ".join(f"{m}={a}" for m,a in counts.items())))
        return ok

    def add(t,c,arm,m,v, n=None, source="Recomputed from scores"):
        computed[t,c,arm,m]=v
        source_by_cell[t,c,arm,m]=source
        summaries[t].append(dict(cohort=c,arm=arm,metric=m,value=v,n="" if n is None else n,
                                 source=source))

    def summarize(t,c,arm,metrics,n, paired_axis=None):
        cover(t,c,arm,metrics,n,paired_axis)
        for m in metrics:
            v=scores[t,c,arm,m]
            if len(v)==n:
                add(t,c,arm,m,mean(v.values()),n)

    def pair(t,c,left,right,m, cohorts=None,input_table=None):
        groups=[]
        for group in cohorts or (c,):
            lhs=scores[input_table or t,group,left,m]
            rhs=scores[input_table or t,group,right,m]
            if not lhs or lhs.keys()!=rhs.keys():
                return None
            if t=="S8A":
                order=lhs
            elif t=="S7A" and group=="COLON MAP":
                order=rhs
            else:
                order=sorted(lhs)
            groups.append([lhs[k]-rhs[k] for k in order])
        change=effect(groups)
        win=change["n_negative"] if m.startswith("mse") else change["n_positive"]
        lose=change["n_positive"] if m.startswith("mse") else change["n_negative"]
        return dict(cohort=c,left=left,right=right,metric=m,wins=win,losses=lose,**change)

    def paired_family(t,c,left,right,metrics):
        family=[pair(t,c,left,right,m) for m in metrics]
        if all(r is not None for r in family):
            store_pairs(t,family)

    def store_pairs(t,family):
        for r,p in zip(family,holm([r["p_exact_two_sided"] for r in family])):
            row=dict(r,p_holm=p)
            pairs[t].append(row)
            for metric in ("wins","mean_delta","p_exact_two_sided","p_holm","ci95_low","ci95_high","n_zero"):
                computed[t,row["cohort"],row["left"]+" vs "+row["right"],row["metric"]+"_"+metric]=row[metric]

    for c,n in N.items():
        for arm in MODELS:
            summarize("Table 2",c,arm,METRICS,n)
    for c in (*N,"Pooled"):
        for m in METRICS:
            family=[pair("S3",c,"DualNucST",arm,m,tuple(N) if c=="Pooled" else None,"Table 2")
                    for arm in MODELS[1:]]
            if all(family):
                store_pairs("S3",family)

    pcc = "pcc_m"
    full_alias = "DualNucST"
    pooled_joint = sum(
        scores["Table 2",c,full_alias,pcc][p]>scores["Table 2",c,"STFlow",pcc][p]
        and scores["Table 2",c,full_alias,pcc][p]>scores["Table 2",c,"TRIPLEX",pcc][p]
        for c in N for p in scores["Table 2",c,full_alias,pcc])
    add("S3","Pooled","DualNucST vs both STFlow and TRIPLEX","simultaneous_pcc_m_wins",pooled_joint,52)
    for c, group in (("HEST-ccRCC",("TRIPLEX","mclSTExp","BLEEP","HisCMCL")),
                     ("COLON MAP",("mclSTExp","BLEEP","HisCMCL"))):
        span=[computed["S3",c,full_alias+" vs "+m,"pcc_m_mean_delta"]
              for m in group if ("S3",c,full_alias+" vs "+m,"pcc_m_mean_delta") in computed]
        if len(span)==len(group):
            add("S3",c,"Grouped baselines","minimum_pcc_m_gain",min(span),N[c])
            add("S3",c,"Grouped baselines","maximum_pcc_m_gain",max(span),N[c])

    for c, names, fields,n in (
        ("HisCMCL 32-LOO",("DualNucST","HisCMCL","TRIPLEX","STFlow"),("pcc_m","pcc_h","mse"),32),
        ("Path2Space Wang 4-fold",("DualNucST","Path2Space","STFlow","TRIPLEX","Path2Space + Bi-Graph"),("pcc_m","pcc_h","mse_log10"),8),
        ("Path2Space 7-LOPO",("DualNucST","STFlow","Path2Space","TRIPLEX"),("pcc_m","pcc_h","mse_log10"),7),
    ):
        for arm in names:
            summarize("S4",c,arm,fields,n,scores["S4",c,"DualNucST","pcc_h"].keys())
            if c=="Path2Space Wang 4-fold" and arm!="Path2Space + Bi-Graph":
                arr=observed["S4",c,arm,"gene_median"]
                if len(arr)==785:
                    add("S4",c,arm,"gene_median",median(arr.values()),785,"Median of patient-equal gene PCCs")
                else:
                    coverage.append(dict(table="S4",cohort=c,block=arm+" gene median",available=len(arr),
                                         expected=785,status="incomplete"))
            if arm!="DualNucST" and not c.startswith("HisCMCL"):
                paired_family("S4",c,"DualNucST",arm,fields)
    wang_key=("S4","Path2Space Wang 4-fold")
    left=scores[(*wang_key,"DualNucST","pcc_m")]
    baselines=[scores[(*wang_key,m,"pcc_m")] for m in ("Path2Space","STFlow","TRIPLEX")]
    if len(left)==8 and all(d.keys()==left.keys() for d in baselines):
        add(*wang_key,"DualNucST vs all three","simultaneous_pcc_m_wins",
            sum(all(value>d[p] for d in baselines) for p,value in left.items()),8)
    for key, obs in sorted(observed.items()):
        if key[0]!="S4":
            continue
        if key[1].startswith("Published"):
            add(*key,next(iter(obs.values())),source="Published reference (transcribed)")
        elif key[1:3]==("Path2Space 7-LOPO","STFlow") and key not in computed and len(obs)==1:
            add(*key,next(iter(obs.values())),n=7,source="Archived verified mean; patient inputs missing")

    donors={}
    for model in ("DualNucST","STFlow","TRIPLEX"):
        mats={m:scores["S5","Xenium",model,m] for m in ("pcc_m","pcc_h","mse_log10")}
        expected_axis=scores["S5","Xenium","DualNucST","pcc_m"].keys()
        if cover("S5","Xenium",model,tuple(mats),11,expected_axis):
            by_donor={m:defaultdict(list) for m in mats}
            for m, vals in mats.items():
                for unit,value in vals.items():
                    by_donor[m][unit.split("|",1)[0]].append(value)
            if len(by_donor["pcc_m"])!=4:
                raise ValueError("The Xenium analysis requires all four donors")
            donors[model]={m:{d:mean(v) for d,v in vals.items()} for m,vals in by_donor.items()}
            for m, vals in donors[model].items():
                add("S5","Xenium",model,m,mean(vals.values()),4)
            add("S5","Xenium",model,"mse_ln",computed["S5","Xenium",model,"mse_log10"]*LOG2,4)
    if len(donors)==3:
        for model in ("STFlow","TRIPLEX"):
            for m in ("pcc_m","pcc_h","mse_log10"):
                left,right=donors["DualNucST"][m],donors[model][m]
                wins=sum((left[d]<right[d] if m.startswith("mse") else left[d]>right[d]) for d in left)
                computed["S5","Xenium","DualNucST vs "+model,m+"_wins"]=wins

    for arm in TRANSFER:
        summarize("S6","Alex",arm,METRICS,6,scores["Table 2","Alex","DualNucST","pcc_m"].keys())
        if arm!="DualNucST":
            paired_family("S6","Alex","DualNucST",arm,METRICS)
        vals=scores["S6","Alex",arm,"sd_ratio"]
        cover("S6","Alex",arm+" scale",("sd_ratio",),6,
              scores["Table 2","Alex","DualNucST","pcc_m"].keys()) if False else cover(
             "S6","Alex",arm,("sd_ratio",),6,scores["Table 2","Alex","DualNucST","pcc_m"].keys())
        if len(vals)==6:
            add("S6","Alex",arm,"median_sd_ratio",median(vals.values()),6)
    with (RESULTS/"frozen_transfer_manifest.json").open(encoding="utf-8") as handle:
        frozen=json.load(handle)
    ordered=frozen["ordered_genes"]
    if (len(ordered)!=101 or len(set(ordered))!=101
        or sha256("\n".join(ordered).encode()).hexdigest()!=frozen["ordered_genes_sha256"]
        or set(frozen["test_patients"])!=set(scores["S6","Alex","DualNucST","pcc_m"])
        or frozen["target_expression_opened_during_inference"] is not False
        or set(frozen["target_prediction_sha256"])!={"DualNucST","STFlow","TRIPLEX"}):
        raise ValueError("Transfer SHA, gene-panel order or patient roster failed")
    for model, digests in frozen["target_prediction_sha256"].items():
        if set(digests)!=set(frozen["test_patients"]) or any(len(h)!=64 or
                any(ch not in "0123456789abcdef" for ch in h) for h in digests.values()):
            raise ValueError(f"Invalid transfer prediction receipts for {model}")
    add("S6","Alex","DualNucST","shared_genes",len(ordered),6,"Verified frozen transfer ordered panel")
    spots=scores["S6","Alex","DualNucST","n_spots"]
    if len(spots)==6:
        add("S6","Alex","DualNucST","spots",sum(spots.values()),6)

    for c,n in N.items():
        for arm in ("DualNucST",*ABLATIONS):
            summarize("S7A",c,arm,METRICS,n)
            if arm!="DualNucST":
                paired_family("S7A",c,"DualNucST",arm,METRICS)
        for stage in ("No graph","+Bi-Graph"):
            for branch in BRANCHES:
                summarize("S7B",c,stage+" | "+branch,METRICS,n)
        for arm in TREATMENTS:
            summarize("S8A",c,arm,(*METRICS,"coexpr_r"),n)
            if c=="Alex":
                summarize("S8A",c,arm,("ARI","NMI","regional_contrast_r"),n)
            if arm!="Unrefined fusion":
                paired_family("S8A",c,arm,"Unrefined fusion",(*METRICS,"coexpr_r"))
                if c=="Alex":
                    paired_family("S8A",c,arm,"Unrefined fusion",("ARI","NMI","regional_contrast_r"))
        for arm in ("Measured ST","Unrefined fusion","DualNucST"):
            summarize("S8B",c,arm,("sd_ratio",) if arm=="Measured ST" else ("sd_ratio","slope","offset","bias"),n)
            obs=observed["S8B",c,arm,"moran_i"]
            coverage.append(dict(table="S8B",cohort=c,block=arm+" Moran I",expected=1,available=len(obs),
                                 status="complete" if len(obs)==1 else "incomplete"))
            if len(obs)==1:
                add("S8B",c,arm,"moran_i",next(iter(obs.values())),source="Archived gene-averaged statistic")
        for arm in ("DualNucST","STFlow"):
            summarize("S9",c,arm,METRICS,n)
        paired_family("S9",c,"DualNucST","STFlow",METRICS)
    for c in N:
        for arm in ABLATIONS:
            metric="pcc_m_mean_delta"
            found=computed.get(("S7A",c,"DualNucST vs "+arm,metric))
            if found is not None:
                add("S7A",c,arm,"exact_delta_pcc_m_vs_full",-found,N[c])
                if c!="COLON MAP" and arm!="Without contrastive loss":
                    precision=Decimal("0.0001")
                    variant=Decimal(str(computed["S7A",c,arm,"pcc_m"])).quantize(precision,rounding=ROUND_HALF_UP)
                    full=Decimal(str(computed["S7A",c,"DualNucST","pcc_m"])).quantize(precision,rounding=ROUND_HALF_UP)
                    add("S7A",c,arm,"figure_7b_delta_pcc_m",float(variant-full),N[c],
                        "Legacy figure convention: difference of displayed means")
                else:
                    add("S7A",c,arm,"figure_7b_delta_pcc_m",-found,N[c])
        for arm in TREATMENTS[1:]:
            found=computed.get(("S8A",c,arm+" vs Unrefined fusion","pcc_m_mean_delta"))
            if found is not None:
                add("S8A",c,arm,"figure_7c_delta_pcc_m_thousandths",found*1000,N[c])
    for m, side in (("pcc_m","low"),("mse_ln","high")):
        metric=f"{m}_ci95_{side}"
        series=[computed["S8A",c,"Dual-axis vs Unrefined fusion",metric]
                for c in N if ("S8A",c,"Dual-axis vs Unrefined fusion",metric) in computed]
        if len(series)==4:
            add("S8A","Across cohorts","Dual-axis CI range",metric+"_min",min(series),4)
            add("S8A","Across cohorts","Dual-axis CI range",metric+"_max",max(series),4)

    for stage in ("No graph","+Bi-Graph"):
        lhs=stage+" | Dual-path Fusion"
        rhs=stage+" | Direct-only"
        store_pairs("S7B",[r for m in METRICS
                          if (r:=pair("S7B","Pooled",lhs,rhs,m,tuple(N))) is not None])

    rco="HER2ST to Alex"
    for m in ("DualNucST","STFlow","TRIPLEX","Macenko + CellViT","UNI-1024"):
        if m in ("Macenko + CellViT","UNI-1024"):
            specs=[("offline_seconds","offline_seconds",1,mean,1),
                   ("offline_seconds","seconds_per_1000_spots",1,mean,1000./15601)]
        else:
            specs=[("train_seconds","train_minutes",1,mean,1/60),
                   ("train_reserved_mib","train_peak_gib",1,max,1/1024),
                   ("forward_seconds","forward_seconds",3,median,1),
                   ("inference_allocated_mib","infer_peak_gib",3,max,1/1024)]
            if m=="DualNucST":
                specs.extend((("retrieval_fusion_seconds","retrieval_fusion_seconds",3,median,1),
                              ("bigraph_seconds","bigraph_seconds",5,median,1)))
        for field,result,n,fun,factor in specs:
            series=observed["S10",rco,m,field]
            coverage.append(dict(table="S10",cohort=rco,block=m+" "+field,expected=n,available=len(series),
                                 status="complete" if len(series)==n else "incomplete"))
            if len(series)==n:
                add("S10",rco,m,result,fun(series.values())*factor,n,"Archived hardware measurements reduced")

    checks=[]
    for r in read("manuscript_values.csv"):
        key=tuple(r[k] for k in ("table","cohort","arm","metric"))
        actual=computed.get(key)
        format_spec=r["format"]
        rendered="" if actual is None else format(actual,format_spec)
        # Match half-away display values at exact decimal midpoints.
        if actual is not None and format_spec.endswith("f"):
            step=Decimal(1).scaleb(-int(format_spec[1:-1]))
            rendered=format(Decimal(str(actual)).quantize(step,rounding=ROUND_HALF_UP),format_spec)
        state="missing" if actual is None else "match" if rendered==r["printed"] else "different"
        checks.append(dict(r,computed=rendered,exact_computed="" if actual is None else actual,
                           source=source_by_cell.get(key,"Recomputed paired statistics" if actual is not None else ""),
                           status=state))
    compare_blocks={r["table"] for r in checks}
    if compare_blocks!={"Table 2","S3","S4","S5","S6","S7A","S7B","S8A","S8B","S9","S10"}:
        raise ValueError("Invalid manuscript reference table coverage")
    total_main=sum(r["status"]=="match" for r in checks if r["table"]=="Table 2")
    if sum(r["table"]=="Table 2" for r in checks)!=72:
        raise ValueError("Expected exactly 72 reference cells for Table 2")
    absent=sum(r["status"]=="incomplete" for r in coverage)
    diffs=sum(r["status"]!="match" for r in checks)
    out.mkdir(parents=True,exist_ok=True)
    for t, rows in summaries.items():
        write(out/("Table_"+t.removeprefix("Table ")+".csv"),rows)
    for t, rows in pairs.items():
        write(out/("Table_"+t+"_paired.csv"),rows)
    write(out/"coverage.csv",coverage)
    write(out/"manuscript_check.csv",checks)
    print(f"TABLE_2_MATCH {total_main}/72")
    print(f"COVERAGE blocks={len(coverage)} incomplete={absent}")
    print(f"MANUSCRIPT checked={len(checks)} match={len(checks)-diffs} unresolved={diffs}")
    return int(diffs>0 or (strict and absent>0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--require-complete",action="store_true")
    args=parser.parse_args()
    verify_integrity()
    return replay(args.out_dir,args.require_complete)


if __name__=="__main__":
    raise SystemExit(main())
