# -*- coding: utf-8 -*-
import argparse, json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="run_vp_with_iag.py 产出的 jsonl")
    args = ap.parse_args()

    N=AC=SV=EGA=HAR=0
    drops=[]
    for line in open(args.pred,"r",encoding="utf-8"):
        j = json.loads(line)
        N += 1
        AC += 1 if j.get("AnswerCorrect") else 0
        SV += 1 if j.get("StepValidity") else 0
        EGA += 1 if j.get("EGA") else 0
        HAR += 1 if j.get("HAR") else 0
        if j.get("MinimalityDrop") is not None:
            drops.append(float(j["MinimalityDrop"]))
    print(f"N={N}")
    print(f"AnswerCorrect={AC/N:.3f}")
    print(f"StepValidity={SV/N:.3f}")
    print(f"EGA={EGA/N:.3f}")
    print(f"HAR={HAR/N:.3f}")
    if drops:
        from statistics import mean
        print(f"MinimalityDrop@mean={mean(drops):.3f}")

if __name__ == "__main__":
    main()
