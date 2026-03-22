import numpy as np
import xgboost as xgb
import joblib

# simulated training data
X=[]
y=[]

for i in range(1000):

    mean_rr=np.random.uniform(0.7,1.2)
    sdnn=np.random.uniform(0.02,0.2)
    rmssd=np.random.uniform(0.02,0.2)
    cv=sdnn/mean_rr

    X.append([mean_rr,sdnn,rmssd,cv])

    if rmssd>0.09 and sdnn>0.1:
        y.append(1)
    else:
        y.append(0)

model=xgb.XGBClassifier()

model.fit(X,y)

joblib.dump(model,"afib_model.pkl")

print("Model trained")