import os
import earthaccess

earthaccess.login()

OUT = "/scratch4/willwu/datas/NY/airbone/"  
os.makedirs(OUT, exist_ok=True)

res = earthaccess.search_data(
    concept_id="C3880706941-LARC_CLOUD",
    count=500,
)


no2 = [g for g in res if "NO2" in g["umm"]["GranuleUR"]]
print(len(no2), "granules NO2,", round(sum((g.size or 0) for g in no2) / 1024, 2), "GB")


todo = []
for g in no2:
    names = [os.path.basename(l) for l in g.data_links()]
    if all(os.path.exists(os.path.join(OUT, n)) for n in names):
        continue
    todo.append(g)
print(len(todo), "to download")

if todo:
    files = earthaccess.download(todo, OUT)
    print(len(files), "files downloaded in", OUT)


print(sorted(os.listdir(OUT)))