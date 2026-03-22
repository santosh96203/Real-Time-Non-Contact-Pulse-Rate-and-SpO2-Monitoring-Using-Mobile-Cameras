import uuid
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from scipy.signal import butter, filtfilt, welch

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

sessions = {}

FS = 30
LOW = 0.7
HIGH = 3.0
WINDOW = 60


def bandpass(sig):
    b, a = butter(2, [LOW/(0.5*FS), HIGH/(0.5*FS)], btype="band")
    return filtfilt(b, a, sig)


def chrom_rppg(rgb):

    rgb = np.array(rgb)

    r = rgb[:,0]
    g = rgb[:,1]
    b = rgb[:,2]

    r = r/np.mean(r)
    g = g/np.mean(g)
    b = b/np.mean(b)

    X = 3*r - 2*g
    Y = 1.5*r + g - 1.5*b

    alpha = np.std(X)/(np.std(Y)+1e-6)

    S = X - alpha*Y

    return S


def estimate_bpm(sig):

    f, p = welch(sig, FS)

    mask = (f>LOW) & (f<HIGH)

    bpm = f[mask][np.argmax(p[mask])] * 60

    return int(bpm)


def signal_quality(sig):

    f,p = welch(sig,FS)

    mask=(f>LOW)&(f<HIGH)

    return float(np.sum(p[mask])/(np.sum(p)+1e-6))


def hrv(rr):

    rr=np.array(rr)

    sdnn=np.std(rr)

    rmssd=np.sqrt(np.mean(np.diff(rr)**2)) if len(rr)>1 else 0

    return sdnn,rmssd


def afib_probability(rr):

    if len(rr)<10:
        return 0

    rr=np.array(rr)

    mean_rr=np.mean(rr)
    sdnn=np.std(rr)
    rmssd=np.sqrt(np.mean(np.diff(rr)**2))

    cv=sdnn/mean_rr

    score=(rmssd+sdnn+cv)/3

    return float(min(score*3,1))


@app.get("/", response_class=HTMLResponse)
async def home():

    with open("app.html") as f:
        return f.read()


@app.post("/start")
async def start():

    sid=str(uuid.uuid4())

    sessions[sid]={
        "rgb":[],
        "rr":[],
        "bpm":[],
        "signal":[]
    }

    return {"session_id":sid}


@app.post("/frame")
async def frame(req:Request):

    d=await req.json()

    sid=d["session_id"]

    s=sessions[sid]

    r=np.mean([d["forehead"][0],d["left"][0],d["right"][0]])
    g=np.mean([d["forehead"][1],d["left"][1],d["right"][1]])
    b=np.mean([d["forehead"][2],d["left"][2],d["right"][2]])

    s["rgb"].append([r,g,b])
    s["rgb"]=s["rgb"][-FS*WINDOW:]

    if len(s["rgb"])<FS*8:
        return {"valid":False}

    sig=chrom_rppg(s["rgb"])

    sig=bandpass(sig)

    bpm=estimate_bpm(sig)

    rr=60/bpm

    s["rr"].append(rr)
    s["rr"]=s["rr"][-60:]

    s["bpm"].append(bpm)
    s["bpm"]=s["bpm"][-60:]

    avg_bpm=np.mean(s["bpm"])

    sdnn,rmssd=hrv(s["rr"])

    afib=afib_probability(s["rr"])

    quality=signal_quality(sig)

    s["signal"].append(float(sig[-1]))
    s["signal"]=s["signal"][-300:]

    return{
        "valid":True,
        "bpm":bpm,
        "avg_bpm":round(avg_bpm,1),
        "sdnn":round(sdnn,3),
        "rmssd":round(rmssd,3),
        "quality":round(quality,2),
        "afib_prob":round(afib,2),
        "signal":s["signal"]
    }