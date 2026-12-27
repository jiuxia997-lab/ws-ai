"""Explain archived raw losses without altering the model or applying a new gate."""
from collections import Counter
from r182_position import quality
from r182_screen import data,OUT,read


def breakdown(tag,name):
    result = Counter()
    records = read(OUT/f"{name}-{tag}.json")
    net = 0
    for z,row in zip(data(tag),records,strict=True):
        a = row["raw"]
        assert (a["seed"],a["number"])==(z["seed"],z["number"])
        i,j,k = a["indices"]
        net+=int(j==k)-int(i==k)
        if i!=k or j==i:
            continue
        delta = z["values"][z["ids"].index(j)]-z["values"][z["ids"].index(i)]
        q = float(delta.mean())
        result["total"]+=1
        result[quality(delta)]+=1
        result["equal" if q==0 else "below" if q<0 else "positive_under_margin" if q<.015 else "above"]+=1
    m = read(OUT/"summary.json")["results"][name][tag]["raw"]["main"]
    assert net==m["net"] and result["total"]==m["lost"]
    return result


if __name__=="__main__":
    for tag in ("g1","g2"):
        print(tag,breakdown(tag,"conditional"))
