# Kaggle: escenas con Wan2.1 T2V 1.3B + LoRA CausVid (pocos pasos, sin CFG). PROMPTS se inyecta arriba.
import os, sys, time, json, subprocess
os.system("pip install -q -U diffusers==0.35.2 transformers accelerate peft ftfy imageio imageio-ffmpeg sentencepiece > /dev/null 2>&1")
import torch
t0 = time.time()
MID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
NEG = "realistic photo, live action, blurry, low quality, deformed, extra fingers, distorted face, text, subtitles, watermark, jpeg artifacts, ugly, bad anatomy, static"
W, H = 480, 832
if len(sys.argv) == 1:
    from diffusers import WanPipeline
    pipe = WanPipeline.from_pretrained(MID, transformer=None, vae=None, torch_dtype=torch.bfloat16)
    embs = []
    with torch.no_grad():
        for p in PROMPTS:
            pe, ne = pipe.encode_prompt(prompt=p["prompt"], negative_prompt=NEG, do_classifier_free_guidance=True, device=torch.device("cpu"), dtype=torch.bfloat16)
            embs.append((pe.float(), ne.float()))
    torch.save(embs, "/kaggle/working/embs.pt"); del pipe
    print("encoded", round(time.time() - t0), flush=True)
    n = max(1, torch.cuda.device_count())
    procs = []
    for g in range(n):
        ids = [i for i in range(len(PROMPTS)) if i % n == g]
        procs.append(subprocess.Popen([sys.executable, __file__, ",".join(map(str, ids))], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))))
    for p in procs: p.wait()
    os.remove("/kaggle/working/embs.pt")
    print("ALL DONE", round(time.time() - t0), sorted(os.listdir("/kaggle/working")), flush=True)
else:
    from diffusers import AutoencoderKLWan, WanPipeline
    from diffusers.utils import export_to_video
    ids = [int(x) for x in sys.argv[1].split(",") if x]
    embs = torch.load("/kaggle/working/embs.pt")
    vae = AutoencoderKLWan.from_pretrained(MID, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(MID, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=torch.float16)
    fast = True
    try:
        pipe.load_lora_weights("Kijai/WanVideo_comfy", weight_name="Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors", adapter_name="causvid")
        pipe.set_adapters(["causvid"], adapter_weights=[0.9])
        print("LoRA ok", flush=True)
    except Exception as e:
        fast = False; print("LoRA FALLO", repr(e)[:300], flush=True)
    pipe.to("cuda")
    for i in ids:
        t1 = time.time(); P = PROMPTS[i]
        pe, ne = embs[i]
        kw = dict(num_inference_steps=8, guidance_scale=1.0) if fast else dict(num_inference_steps=20, guidance_scale=5.0, negative_prompt_embeds=ne.to("cuda", torch.float16))
        out = pipe(prompt_embeds=pe.to("cuda", torch.float16), height=H, width=W, num_frames=P.get("nf", 49),
                   generator=torch.Generator("cuda").manual_seed(P.get("seed", 100 + i)), **kw).frames[0]
        export_to_video(out, "/kaggle/working/%s.mp4" % P["id"], fps=16)
        print("clip", P["id"], round(time.time() - t1), "s", flush=True)
