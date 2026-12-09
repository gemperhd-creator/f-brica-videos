# Genera cada frase del guion como un wav suelto (misma voz y tonos que la skill voz-clonada-leo)
import os, re, subprocess, sys
import numpy as np, soundfile as sf, torch
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
TONOS = {"normal":(0.60,0.40,1.00,1.00),"alegre":(0.85,0.30,1.03,1.05),"triste":(0.30,0.55,0.95,0.90),
 "sorpresa":(0.95,0.30,1.04,1.02),"enfado":(0.90,0.35,0.98,1.03),"miedo":(0.75,0.35,1.02,1.04)}
def leer(r):
    out=[]
    for l in open(r,encoding="utf-8"):
        l=l.strip()
        if not l: continue
        m=re.match(r"^\[(\w+)\]\s*(.*)$",l)
        e,t=(m.group(1).lower(),m.group(2)) if m else ("normal",l)
        out.append((e if e in TONOS else "normal",t))
    return out
def recortar(a):
    p=np.max(np.abs(a)) if len(a) else 0
    if p==0: return a
    i=np.where(np.abs(a)>p*0.02)[0]; return a[max(0,i[0]-200):i[-1]+600]
def retocar(a,sr,tono,vel):
    if tono==1.0 and vel==1.0: return a
    sf.write("/tmp/_vin.wav",a,sr)
    subprocess.run(["ffmpeg","-y","-loglevel","error","-i","/tmp/_vin.wav","-af",f"asetrate={int(sr*tono)},aresample={sr},atempo={vel/tono:.4f}","/tmp/_vout.wav"],check=True)
    return sf.read("/tmp/_vout.wav",dtype="float32")[0]
guion,ref,ini,fin,outd=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
os.makedirs(outd,exist_ok=True)
dev="cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(os.cpu_count() or 4)
torch.manual_seed(7)
m=ChatterboxMultilingualTTS.from_pretrained(device=dev)
for i,(e,t) in enumerate(leer(guion)):
    if i<ini or i>=fin: continue
    ex,cfg,tono,vel=TONOS[e]
    limpio=t.replace("«","").replace("»","")
    w=m.generate(limpio,language_id="es",audio_prompt_path=ref,exaggeration=ex,cfg_weight=cfg)
    a=retocar(recortar(w.squeeze(0).cpu().numpy().astype(np.float32)),m.sr,tono,vel)
    sf.write(f"{outd}/l{i:03d}.wav",a,m.sr); print(i,len(a)/m.sr,flush=True)
