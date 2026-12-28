"""Narrated, synchronized replay of retained CUDA trajectories. No generative video."""
import argparse
import asyncio
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import wave
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
RUN = HERE/"evidence"
OUT = HERE/"delivery"
FPS = 25
VOICE = "en-US-AndrewNeural"
RATE = "-4%"
NAME = "two_humanoids_queue_aware_tray_handoff"


def prepare():
    assert json.loads((RUN/"audit.json").read_text())["passed"]
    summary = json.loads((RUN/"summary.json").read_text())
    episodes = summary["episodes"]
    stats = {}
    for policy in ("timeout","queue_aware"):
        rows = [r for r in episodes if r["policy"]==policy]
        stats[policy] = {"n":len(rows),"drops":sum(r["drop_episode"] for r in rows),
                         "complete":sum(r["completed_handoff"] for r in rows)}
    wait = [r["retention_after_issue_s"] for r in episodes if r["profile"]=="late_receipt" and r["policy"]=="queue_aware"]
    base = [r["retention_after_issue_s"] for r in episodes if r["profile"]=="late_receipt" and r["policy"]=="timeout"]
    extra = sum(wait)/len(wait)-sum(base)/len(base)
    a,b=stats["timeout"],stats["queue_aware"]
    cues = [
        ("intro","The handoff problem","timely",0,2.5,
         "Two humanoids are passing a tray. The blue robot gives it to the green robot. But a command being sent does not mean the receiving robot is already holding the load."),
        ("physics","Actual simulated motion","timely",2.5,3.5,
         "Both comparisons use the same articulated robot models, control targets, and random disturbances. An Nvidia GPU integrates the joints, the free tray, two payloads, gravity, and contact. The feet are anchored and the grippers are idealized."),
        ("normal1","1 / Normal delivery","timely",0,4.3,
         "First, normal delivery. Both receivers approach the handles and establish support. A matching receipt tells the giver that the receiver has committed to holding the tray."),
        ("normal2","1 / Normal delivery","timely",4.3,10,
         "Both givers release, and both receivers carry the tray away. Queue awareness does not have to change a successful handoff. The same low level motion controller operates on both sides."),
        ("late1","2 / The grasp command arrives late","late_grasp",2.5,4.3,
         "Now the grasp command is delayed. On the left, a timeout allows release after one point eight seconds. On the right, unresolved ownership remains active task state. The giver still owns the load."),
        ("late2","2 / Watch the tray, not just the receipt","late_grasp",4.3,5.4,
         "Watch the tray and the close ups. The timeout expires before the receiver grasps it. The left tray falls under gravity. The queue aware giver keeps holding because no support receipt has arrived."),
        ("late3","2 / Delayed execution, completed handoff","late_grasp",5.4,10,
         "The delayed command finally arrives on the right. The receiver approaches, grasps, and confirms support. Only then does the giver release. The receiver carries the tray and its payloads."),
        ("receipt1","3 / Support is real; the receipt is late","late_receipt",2.5,4.3,
         "A late receipt is different from a late grasp. Here both receivers are already supporting the tray, but the confirmation message is delayed. Physical state and the coordinator's knowledge are not the same thing."),
        ("receipt2","3 / Waiting has a measurable cost","late_receipt",4.3,10,
         f"Both handoffs succeed in this case. The queue aware policy waits for confirmation, retaining the tray about {extra:.1f} seconds longer on average. This is a real availability cost, not a free safety improvement."),
        ("failure1","4 / A receiver that never grasps","failed_grasp",2.5,4.3,
         "Finally, the receiver misses the handles. It never establishes support. The same fault is applied on both sides. There is no valid support receipt to unlock the queue aware handoff."),
        ("failure2","4 / Retaining is not completing","failed_grasp",4.3,10,
         "The timeout policy drops the tray. The queue aware policy retains it and eventually aborts. That avoids this drop, but it does not complete the task. A real system would need a recovery plan or human assistance."),
        ("results","Measured outcomes across four matched seeds","late_grasp",10,10,
         f"Across four scenarios and four matched seeds, the timeout arm dropped the tray in {a['drops']} of {a['n']} episodes and completed {a['complete']}. The queue aware arm dropped it in {b['drops']} of {b['n']} and completed {b['complete']}. These are small synthetic tests, not deployment reliability estimates."),
        ("limits","What this does, and does not, demonstrate","late_receipt",8,10,
         "The lesson is task coordination: distinguish a pending command, a physical grasp, and a confirmed transfer of responsibility. This assumes the receiver keeps its support commitment. Anchored stances and ideal grip constraints do not validate balance, finger friction, or real robot safety."),
    ]
    OUT.mkdir(exist_ok=True)
    result = [{"id":i,"title":title,"profile":profile,"sim_start":start,"sim_end":end,"text":text}
              for i,title,profile,start,end,text in cues]
    (OUT/"narration.json").write_text(json.dumps({"voice":VOICE,"rate":RATE,"cues":result,"stats":stats},indent=2)+"\n")
    print(f"Prepared {len(result)} cues; {sum(len(c['text'].split()) for c in result)} words")


def srt_time(t):
    ms=round(t*1000); return f"{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}"


async def speech():
    import edge_tts
    source=json.loads((OUT/"narration.json").read_text())
    voice_dir=OUT/"speech"; voice_dir.mkdir(exist_ok=True)
    timeline=[]; captions=[]; wavs=[]; clock=0.
    started=time.perf_counter()
    for cue in source["cues"]:
        key=hashlib.sha256((VOICE+RATE+cue["text"]).encode()).hexdigest()[:12]
        mp3=voice_dir/f"{cue['id']}_{key}.mp3"; wav=mp3.with_suffix(".wav")
        if not mp3.exists() or mp3.stat().st_size<1000:
            for attempt in range(3):
                try:
                    await edge_tts.Communicate(cue["text"],VOICE,rate=RATE).save(str(mp3))
                    break
                except edge_tts.exceptions.NoAudioReceived:
                    if attempt==2: raise
                    await asyncio.sleep(2*(attempt+1))
        subprocess.run(["ffmpeg","-y","-v","error","-i",str(mp3),"-ac","1","-ar","48000","-c:a","pcm_s16le",str(wav)],check=True)
        with wave.open(str(wav),"rb") as f:
            audio=f.readframes(f.getnframes()); duration=f.getnframes()/f.getframerate()
        segment=math.ceil((duration+1.0)*FPS)/FPS
        start=clock+.35
        timeline.append({**cue,"start":clock,"end":clock+segment,"audio_start":start,"audio_end":start+duration})
        words=cue["text"].split()
        pieces=[" ".join(words[j:j+17]) for j in range(0,len(words),17)]
        offset=0
        for piece in pieces:
            width=len(piece.split())/len(words)*duration
            captions.append({"start":start+offset,"end":start+offset+width,"text":piece})
            offset+=width
        wavs.extend([bytes(round(.35*48000)*2),audio,bytes(round((segment-.35-duration)*48000)*2)])
        clock+=segment
        print(cue["id"],round(duration,2),flush=True)
    with wave.open(str(OUT/"narration.wav"),"wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(48000); f.writeframes(b"".join(wavs))
    (OUT/"timeline.json").write_text(json.dumps({"duration_s":clock,"fps":FPS,"cues":timeline,"captions":captions,"voice":VOICE,"speech_preparation_s":time.perf_counter()-started},indent=2)+"\n")
    (OUT/f"{NAME}.srt").write_text("\n\n".join(f"{i+1}\n{srt_time(c['start'])} --> {srt_time(c['end'])}\n{c['text']}" for i,c in enumerate(captions))+"\n",encoding="utf-8")


@lru_cache(maxsize=30)
def font(size,bold=False):
    from PIL import ImageFont
    return ImageFont.truetype("C:/Windows/Fonts/"+("segoeuib.ttf" if bold else "segoeui.ttf"),size)


def label(draw,xy,text,size=26,color="#243431",bold=False):
    draw.text(xy,str(text),font=font(size,bold),fill=color)


def wrap(draw,text,width,size):
    rows=[]; row=""
    for word in text.split():
        trial=(row+" "+word).strip()
        if draw.textlength(trial,font=font(size))>width and row:
            rows.append(row); row=word
        else: row=trial
    return rows+[row]


class Film:
    def __init__(self,preview_only=False):
        import mujoco
        import numpy as np
        self.mj,self.np=mujoco,np
        self.summary=json.loads((RUN/"summary.json").read_text())
        self.audit=json.loads((RUN/"audit.json").read_text())
        self.logs=json.loads(gzip.decompress((RUN/"frames.json.gz").read_bytes()))
        self.q=np.load(RUN/"trajectories.npz")["qpos"]
        # A neutral sky is a rendering-only change; the saved dynamics are untouched.
        xml=ET.parse(RUN/"scene.xml").getroot()
        xml.find("visual/global").attrib.update(offwidth="912",offheight="500")
        ET.SubElement(xml.find("visual"),"quality",offsamples="2",shadowsize="1024")
        ET.SubElement(xml.find("asset"),"texture",type="skybox",builtin="flat",rgb1=".87 .91 .90",rgb2=".87 .91 .90",width="512",height="512")
        self.model=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding="unicode"))
        # Cluster only display meshes, never the physics model or recorded poses.
        for i in range(self.model.nmesh):
            m=self.model
            va,fa=m.mesh_vertadr[i],m.mesh_faceadr[i]
            vs=m.mesh_vert[va:va+m.mesh_vertnum[i]]
            fs=m.mesh_face[fa:fa+m.mesh_facenum[i]]
            if len(fs)<2300: continue
            cell=.0035 if "hand" in m.mesh(i).name else .009
            _,reps,clusters=np.unique(np.rint(vs/cell).astype(int),axis=0,return_index=True,return_inverse=True)
            for dim in range(3):
                vs[reps,dim]=np.bincount(clusters,weights=vs[:,dim])/np.bincount(clusters)
            reduced=reps[clusters[fs]]
            keep=(reduced[:,0]!=reduced[:,1])&(reduced[:,1]!=reduced[:,2])&(reduced[:,0]!=reduced[:,2])
            reduced=reduced[keep]
            fs[:len(reduced)]=reduced
            m.mesh_facenormal[fa:fa+len(reduced)]=reduced
            m.mesh_facenum[i]=len(reduced)
        self.data=mujoco.MjData(self.model)
        self.renderer=mujoco.Renderer(self.model,height=500,width=912)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
        self.camera=mujoco.MjvCamera(); self.camera.lookat[:]=[0,0,.72]
        self.camera.distance=2.10; self.camera.azimuth=101; self.camera.elevation=-12
        self.close=mujoco.MjvCamera(); self.close.lookat[:]=[0,0,1.02]
        self.close.distance=.82; self.close.azimuth=107; self.close.elevation=-29
        self.options=mujoco.MjvOption(); self.options.geomgroup[3]=0; self.options.sitegroup[:]=0
        if preview_only and not (OUT/"timeline.json").exists():
            cues=json.loads((OUT/"narration.json").read_text())["cues"]
            self.timeline={"cues":[dict(c,start=i*15,end=(i+1)*15) for i,c in enumerate(cues)],"duration_s":15*len(cues),"captions":[]}
        else:
            self.timeline=json.loads((OUT/"timeline.json").read_text())
        self.last={}
        self.drawn={}
        self.stats=json.loads((OUT/"narration.json").read_text())["stats"]
        self.held={r["policy"]:r["mean_giver_retention_after_issue_s"] for r in self.audit["results"] if r["profile"]=="late_receipt"}

    def select(self,t):
        cue=next((c for c in self.timeline["cues"] if c["start"]<=t<c["end"]),self.timeline["cues"][-1])
        f=min(1.,max(0.,(t-cue["start"])/(cue["end"]-cue["start"])))
        sim=cue["sim_start"]+f*(cue["sim_end"]-cue["sim_start"])
        k=min(500,max(0,round(sim/.02)))
        worlds=[next(i for i,r in enumerate(self.logs) if r["profile"]==cue["profile"] and r["policy"]==p) for p in ("timeout","queue_aware")]
        return cue,k,worlds

    def images(self,world,k,zoom):
        from PIL import Image
        key=(world,zoom)
        if key in self.last:
            previous,views=self.last[key]
            # Retain the last pixels while a held pose only jitters below display
            # resolution. Check against the last drawn frame to avoid drift.
            if self.np.max(self.np.abs(self.q[k,world]-self.q[previous,world])) < .00045:
                self.drawn[world]=previous
                return views
        self.data.qpos[:]=self.q[k,world]
        self.mj.mj_forward(self.model,self.data)
        self.close.lookat[:]=self.data.xpos[self.model.body("tray").id]+[0,0,.03]
        self.close.distance=1.13 if zoom else .82
        self.renderer.update_scene(self.data,camera=self.close if zoom else self.camera,scene_option=self.options)
        main=Image.fromarray(self.renderer.render().copy())
        self.renderer.update_scene(self.data,camera=self.camera if zoom else self.close,scene_option=self.options)
        detail=Image.fromarray(self.renderer.render().copy()).resize((340,187),Image.Resampling.BILINEAR)
        self.last[key]=(k,(main,detail))
        self.drawn[world]=k
        return main,detail

    def frame(self,t):
        from PIL import Image,ImageDraw
        im=Image.new("RGB",(1920,1080),"#f4f7f5"); d=ImageDraw.Draw(im)
        cue,k,worlds=self.select(t)
        label(d,(32,14),"Two humanoids. One tray. Who is holding it?",43,bold=True)
        zoom=cue["id"] in ("physics","normal1","normal2","late3","receipt1","receipt2","failure1")
        label(d,(34,73),"Blue gives the tray. Green receives it.    /    Matched CUDA simulation    /    Slow-motion replay",25)
        if cue["id"]=="receipt2":
            extra=self.held["queue_aware"]-self.held["timeout"]
            label(d,(1250,24),f"+{extra:.2f} s held for confirmation",36,"#935000",True)
            label(d,(1250,76),f"Late receipt, 4-seed means: {self.held['timeout']:.2f} s vs {self.held['queue_aware']:.2f} s",25)
        label(d,(34,113),cue["title"],30,bold=True)
        label(d,(1510,117),f"Replay seed {self.logs[worlds[0]]['seed']}  |  t = {k*.02:4.2f} s",24)
        d.line((32,154,1888,154),fill="#bbc9c2",width=2)
        for panel,world in enumerate(worlds):
            x=32+944*panel; row=self.logs[world]["frames"][k]
            label(d,(x,163),"TIMEOUT RELEASE" if panel==0 else "QUEUE-AWARE HANDOFF",29,bold=True)
            issued=self.summary["config"]["command_issue_s"]
            held=max(0.,(row["release_s"] if row["release_s"] is not None else row["t"])-issued)
            label(d,(x+489,164),f"Giver hold since request: {held:.2f} s",25,"#394d54",True)
            main,detail=self.images(world,k,zoom); im.paste(main,(x,207)); im.paste(detail,(x,717))
            if row["drop"]:
                state="TRAY DROPPED"
            elif not row["giver_grip"]:
                state="RECEIVER ONLY" if row["receiver_grip"] else "RELEASE WITHOUT SUPPORT"
            elif "ABORT" in row["decision"]:
                state="ABORTED: GIVER RETAINS TRAY"
            elif row["receiver_grip"]:
                state="BOTH HOLDING"
            else:
                state="GIVER ONLY"
            color="#af303b" if row["drop"] else "#9a5c07" if "HOLD" in state or "ABORT" in state else "#20704a"
            label(d,(x+362,714),state,26,color,True)
            lines=[f"Grasp command: {'DELIVERED' if row['command_delivered'] else 'IN TRANSIT' if row['t']>=issued else 'NOT SENT'}",
                   f"Receiver support: {'LATCHED' if row['receiver_grip'] else 'NOT ESTABLISHED'}",
                   f"Support receipt: {'RECEIVED' if row['receipt_received'] else 'IN QUEUE' if row['pending_receipts'] else 'NOT RECEIVED'}",
                   f"Giver grip: {'HOLDING' if row['giver_grip'] else 'OPEN'}   |   Tray height: {row['tray_xyz'][2]:.2f} m"]
            for j,text in enumerate(lines): label(d,(x+362,758+j*34),text,23)
            if cue["id"]=="results":
                st=self.stats["timeout" if panel==0 else "queue_aware"]
                d.rectangle((x,207,x+911,706),fill="#e6efef")
                label(d,(x+30,225),f"{st['drops']} / {st['n']} episodes with a drop",38,"#af303b" if st["drops"] else "#20704a",True)
                label(d,(x+30,288),f"{st['complete']} / {st['n']} completed handoffs",36,bold=True)
                for off,heading in zip([30,435,575,750],["Condition","Drops","Transfers","Aborts"]):
                    label(d,(x+off,375),heading,25,bold=True)
                for j,r in enumerate(r for r in self.audit["results"] if r["policy"]==self.logs[world]["policy"]):
                    for off,value in zip([30,435,585,750],[r["profile"].replace("_"," ").capitalize(),r["drops"],r["completed"],r["aborts"]]):
                        label(d,(x+off,425+j*53),value,28)
                label(d,(x+30,645),"4 trials per row   /   Below: late grasp, seed 62400",22)
        d.line((32,928,1888,928),fill="#bbc9c2",width=2)
        fraction=t/self.timeline["duration_s"]
        d.rectangle((32,929,32+1856*fraction,934),fill="#2b8165")
        caption=next((c["text"] for c in self.timeline["captions"] if c["start"]<=t<c["end"]),"")
        rows=wrap(d,caption,1820,31)
        for j,text in enumerate(rows): label(d,(48,947+j*39),text,31)
        label(d,(34,1049),"MuJoCo Warp / CUDA dynamics  |  Ideal grip constraints; fixed bases  |  Not real-robot validation",19)
        label(d,(1545,1049),f"{int(t)//60}:{int(t)%60:02} / {int(self.timeline['duration_s'])//60}:{int(self.timeline['duration_s'])%60:02}",19)
        return im

    def close_renderers(self):
        self.renderer.close()


def preview():
    film=Film(preview_only=True)
    for cue in film.timeline["cues"]:
        if cue["id"] in ("normal1","normal2","late2","late3","receipt2","failure2","results"):
            t=cue["start"]+(cue["end"]-cue["start"])*{"receipt2":.20,"normal1":.86,"late2":.33}.get(cue["id"],.5)
            film.frame(t).save(OUT/f"preview_{cue['id']}.jpg",quality=92)
    film.close_renderers()


def render():
    film=Film(); count=round(film.timeline["duration_s"]*FPS)
    target=OUT/f"{NAME}_replay_silent.mp4"
    command=["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080","-r",str(FPS),"-i","-","-an","-c:v","libx264","-preset","fast","-crf","21","-pix_fmt","yuv420p","-movflags","+faststart",str(target)]
    started=time.perf_counter(); process=subprocess.Popen(command,stdin=subprocess.PIPE)
    mapping=[]
    try:
        for i in range(count):
            t=i/FPS; cue,k,worlds=film.select(t)
            process.stdin.write(film.frame(t).tobytes())
            mapping.append({"video_frame":i,"video_t_s":t,"chapter":cue["id"],"physics_frame":k,"physics_t_s":k*.02,"worlds":worlds,"drawn_frames":[film.drawn[w] for w in worlds],"seed":film.logs[worlds[0]]["seed"]})
            if i%250==0: print(f"Rendered {i}/{count}",flush=True)
    finally:
        process.stdin.close(); film.close_renderers()
    if process.wait()!=0: raise RuntimeError("Video encoder failed")
    elapsed=time.perf_counter()-started
    (OUT/"frame_map.json.gz").write_bytes(gzip.compress(json.dumps(mapping,separators=(",",":")).encode(),mtime=0))
    (OUT/"render.json").write_text(json.dumps({"render_and_h264_encode_s":elapsed,"frames":count,"fps":FPS,
        "physics":"MuJoCo Warp CUDA, already retained","graphics":"MuJoCo OpenGL","encoding":"CPU libx264",
        "trajectory_sha256":film.summary["trajectory_sha256"],"render_script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+"\n")
    print(f"Render and encode: {elapsed:.2f} s",flush=True)


def mux():
    started=time.perf_counter()
    target=OUT/f"{NAME}.mp4"
    subprocess.run(["ffmpeg","-y","-v","error","-i",str(OUT/f"{NAME}_replay_silent.mp4"),"-i",str(OUT/"narration.wav"),"-i",str(OUT/f"{NAME}.srt"),"-map","0:v","-map","1:a","-map","2:s","-c:v","copy","-c:a","aac","-b:a","160k","-c:s","mov_text","-metadata:s:s:0","language=eng","-movflags","+faststart",str(target)],check=True)
    (OUT/"mux.json").write_text(json.dumps({"mux_and_aac_encode_s":time.perf_counter()-started,"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),"bytes":target.stat().st_size},indent=2)+"\n")
    print(target)


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("action",choices=["prepare","speech","preview","render","mux"])
    action=parser.parse_args().action
    if action=="speech": asyncio.run(speech())
    else: globals()[action]()
