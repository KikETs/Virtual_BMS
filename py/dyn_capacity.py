import scipy.io as sio, numpy as np, glob, os
eta = 0.9979
for f in sorted(glob.glob(r"D:\VirtualBMS\data\uccs\A002_DYN_*.mat")):
    m = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["DYNData"]
    s2, s3 = m.script2, m.script3
    q3 = eta * float(s3.chgAh[-1]) - float(s3.disAh[-1])
    s1 = m.script1
    q12 = float(s1.disAh[-1]) - eta * float(s1.chgAh[-1]) + float(s2.disAh[-1]) - eta * float(s2.chgAh[-1])
    print(os.path.basename(f), "Q from script3 charge", round(q3, 4), "| from script1+2 discharge", round(q12, 4))