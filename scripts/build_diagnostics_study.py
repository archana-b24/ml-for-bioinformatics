"""Build the deterministic shared synthetic ctDNA diagnostic study.

The study is teaching data, not clinical evidence. It deliberately contains repeated
visits, low-input failures, regional overdispersion and an external-site shift.
"""
from __future__ import annotations
import json, math, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "diagnostics" / "cohort.json"
SEED = 2400
REGION_COUNT = 12

def sigmoid(x: float) -> float: return 1 / (1 + math.exp(-x))
def clamp(x: float, lo: float, hi: float) -> float: return min(hi, max(lo, x))
def poisson(rng: random.Random, lam: float) -> int:
    if lam > 60: return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    limit, product, k = math.exp(-lam), 1.0, 0
    while product > limit:
        k += 1; product *= rng.random()
    return k - 1
def binomial(rng: random.Random, n: int, p: float) -> int:
    if n > 150: return min(n, max(0, round(rng.gauss(n*p, math.sqrt(n*p*(1-p))))))
    return sum(rng.random() < p for _ in range(n))

def build() -> dict:
    rng = random.Random(SEED)
    cohorts = [("development", "A", 240, .20, 58), ("locked_validation", "B", 180, .20, 60), ("external", "C", 180, .08, 68)]
    regions = []
    for j in range(REGION_COUNT):
        regions.append({"region_id": f"R{j+1:02d}", "chromosome": f"chr{1+j%6}", "start": 1_000_000+j*10_000,
            "end": 1_000_240+j*10_000, "tumor_effect": round(rng.uniform(.38,.72),4),
            "tissue_effect": round(rng.uniform(-.08,.08),4), "leukocyte_effect": round(rng.uniform(.03,.16),4),
            "age_effect": round(rng.uniform(.0005,.0025),5), "gc": round(rng.uniform(.32,.68),3),
            "capture_efficiency": round(rng.uniform(.35,.82),3)})
    patients=[]; samples=[]; observations=[]; results=[]
    cancer_types=("lung","colorectal","breast")
    for cohort,site,n,prevalence,mean_age in cohorts:
        for i in range(n):
            pid=f"{site}{i+1:03d}"; age=min(88,max(30,round(rng.gauss(mean_age,11))))
            cancer=int(rng.random()<sigmoid(math.log(prevalence/(1-prevalence))+.018*(age-mean_age)))
            stage=(rng.choices(["I","II","III"],[.40,.35,.25])[0] if cancer else None)
            recurrence=(round(max(45,rng.weibullvariate(640,1.45)),1) if cancer and rng.random()<.38 else None)
            censor=round(rng.uniform(540,1100),1)
            patient={"patient_id":pid,"cohort":cohort,"site":site,"cancer":cancer,
                "cancer_type":rng.choice(cancer_types) if cancer else None,"stage":stage,"age":age,
                "sex":rng.choice(["F","M"]),"recurrence_time":recurrence,"censor_time":censor}
            patients.append(patient)
            visits=2 if rng.random()<.42 else 1
            patient_latent=rng.gauss(0,.07)
            for visit in range(visits):
                sid=f"{pid}-V{visit+1}"; day=visit*180; low=rng.random() < (.22 if site=="C" else .11)
                cfdna=round(max(2,rng.lognormvariate(math.log(16 if low else 31),.34)),1)
                tumor_fraction=(10**rng.uniform(-4.2,-1.7) if cancer else 0)
                if visit and cancer: tumor_fraction *= rng.uniform(.35,1.4)
                hem=int(rng.random()<.06); gdna=round(clamp(rng.betavariate(2,18)+.10*hem,0,1),4)
                lot=f"{site}-L{1+(i+visit)%3}"; operator=f"{site}-O{1+(i+2*visit)%3}"; instrument=f"{site}-I{1+i%2}"
                samples.append({"sample_id":sid,"patient_id":pid,"timepoint":f"visit_{visit+1}","collection_day":day,
                    "lot":lot,"operator":operator,"instrument":instrument,"cfDNA_ng":cfdna,"hemolysis":hem,
                    "gDNA_contamination":gdna,"true_tumor_fraction":round(tumor_fraction,7)})
                region_props=[]; total_unique=0; total_methyl=0
                block_latent=[rng.gauss(0,.055) for _ in range(4)]
                for j,reg in enumerate(regions):
                    available=cfdna*303*reg["capture_efficiency"]*(.58 if low else .72)
                    unique=poisson(rng,max(.2,available/REGION_COUNT)); background=poisson(rng,unique*(.0015+.001*hem))
                    p=.035+patient_latent+block_latent[j//3]+reg["age_effect"]*(age-50)+reg["leukocyte_effect"]*gdna
                    p += cancer*reg["tumor_effect"]*clamp(tumor_fraction*35,0,1) + (.045 if site=="C" else 0)
                    p=clamp(p,.001,.98); methyl=binomial(rng,unique,p)
                    observations.append({"sample_id":sid,"region_id":reg["region_id"],"unique_molecules":unique,
                        "methylated_molecules":methyl,"background_events":background,"detected":int(methyl>=2)})
                    total_unique+=unique; total_methyl+=methyl; region_props.append(methyl/max(unique,1))
                score=sum(region_props)/len(region_props)*8 + .012*(age-60) + (.30 if site=="C" else 0)
                no_call=int(cfdna<8 or total_unique<350 or rng.random()<(.035 if low else .006))
                call=int(not no_call and score>=1.0); comparator=int(cancer and rng.random()<(.82 if stage!="I" else .65))
                results.append({"sample_id":sid,"score":round(score,4),"call":call,"no_call":no_call,
                    "no_call_reason":"low_input_or_unique_depth" if no_call else None,"comparator_call":comparator,
                    "total_unique_molecules":total_unique,"total_methylated_molecules":total_methyl})
                if visit == 0:
                    patient["score"] = round(score,4)
                    patient["no_call"] = no_call
    return {"meta":{"seed":SEED,"synthetic":True,"schema_version":2,"purpose":"Teaching only; not clinical evidence"},
        "truth":{"nominal_prevalence":{"A":.20,"B":.20,"C":.08},"external_site_methylation_shift":.045,
            "external_score_shift":.30,"age_background_effect":True,"repeated_visits":True,"correlated_region_blocks":4},
        "patients":patients,"samples":samples,"regions":regions,"observations":observations,"results":results}

def validate(study: dict) -> None:
    assert len(study["patients"]) == 600 and len(study["regions"]) == REGION_COUNT
    pids={x["patient_id"] for x in study["patients"]}; sids={x["sample_id"] for x in study["samples"]}
    assert all(x["patient_id"] in pids for x in study["samples"])
    assert all(x["sample_id"] in sids for x in study["observations"]+study["results"])
    assert len(study["observations"]) == len(study["samples"])*REGION_COUNT
    assert all(0 <= x["methylated_molecules"] <= x["unique_molecules"] for x in study["observations"])

def main() -> None:
    study=build(); validate(study); OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(study,separators=(",",":")),encoding="utf-8")
    print(f"wrote {OUT}: {len(study['patients'])} patients, {len(study['samples'])} samples, {len(study['observations'])} observations")
if __name__ == "__main__": main()
