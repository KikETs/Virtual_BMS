import scipy.io as sio, numpy as np
m = sio.loadmat(r"D:\VirtualBMS\data\uccs\A002_OCV_P25.mat", squeeze_me=True, struct_as_record=False)["OCVData"]
S = [m.script1, m.script2, m.script3, m.script4]
dis = [float(s.disAh[-1]) for s in S]; chg = [float(s.chgAh[-1]) for s in S]
eta = sum(dis) / sum(chg); Q = dis[0] + dis[1] - eta * (chg[0] + chg[1])
print("dis", np.round(dis, 4), "chg", np.round(chg, 4), "eta", round(eta, 5), "Q_cv", round(Q, 4))
for n, s in (("s1", S[0]), ("s3", S[2])):
    st = s.step; v = s.voltage; i = s.current
    a = np.where(st == 2)[0]
    print(n, "rest before", round(float(v[a[0]-1]), 4), "first load", round(float(v[a[0]]), 4), round(float(v[a[0]+1]), 4), "I", round(float(i[a[0]+1]), 4), "| last load", round(float(v[a[-1]]), 4), "rest after first/last", round(float(v[a[-1]+1]), 4), round(float(v[-1]), 4))
print("script3 first V", round(float(S[2].voltage[0]), 4), "script2 end V", round(float(S[1].voltage[-1]), 4), "script4 end V", round(float(S[3].voltage[-1]), 4))