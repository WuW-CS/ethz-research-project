import h5py, numpy as np
import earthaccess
earthaccess.login()

# f = "/scratch4/willwu/datas/NY/airbone/LISTOS-GCAS-NO2_NASA-AIRCRAFT_20180719_R0_PM_250MX250M.h5"
# with h5py.File(f, "r") as h:
#     print(b"\n".join(h["METADATA/README"][:]).decode(errors="ignore"))
#     print(h["METADATA/FlightInfo"][0].decode(errors="ignore"))

#     v = h["SCIENCE_PRODUCTS/NO2_VCOLBELOWAIRCRAFT"]
#     print("attrs:", dict(v.attrs))
#     vc = v[:]
#     print("col0: min/max/mean", np.nanmin(vc[:,0]), np.nanmax(vc[:,0]), np.nanmean(vc[:,0]))
#     print("col1: min/max/mean", np.nanmin(vc[:,1]), np.nanmax(vc[:,1]), np.nanmean(vc[:,1]))
#     print("n fill (<-900):", (vc[:,0] < -900).sum(), "| n NaN:", np.isnan(vc[:,0]).sum())

#     t = h["GEOLOCATION_PARAMETERS/TIME_STAMP"]
#     print("time attrs:", dict(t.attrs), "| range:", t[:].min(), t[:].max())
#     print("DATE sample:", h["GEOLOCATION_PARAMETERS/DATE"][:3])

#     cf = h["SCENE_INFORMATION/CLOUDFLAG"][:]
#     print("cloudflag values:", np.unique(cf, return_counts=True))

#     print("track num:", np.unique(h["GEOLOCATION_PARAMETERS/ACR_TRACK_NUM"][:])[[0,-1]])
#     lat = h["GEOLOCATION_PARAMETERS/LAT"][:]; lon = h["GEOLOCATION_PARAMETERS/LON"][:]
#     print("lat range:", np.nanmin(lat), np.nanmax(lat), "| lon range:", np.nanmin(lon), np.nanmax(lon))

res = earthaccess.search_data(concept_id="C3880706941-LARC_CLOUD", count=200)
no2 = [g for g in res if "NO2" in g["umm"]["GranuleUR"]]
tot = sum(g.size  for g in no2)  # taille en MB
print(len(no2), "files NO2,", tot/1024, "GB")