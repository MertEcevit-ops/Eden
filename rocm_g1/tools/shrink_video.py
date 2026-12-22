"""Re-encode a video for phones / the repo (max 1280 px wide, 25 fps, H.264 CRF 28):  python shrink_video.py IN.mp4 OUT.mp4"""
import sys, av
from fractions import Fraction
src=av.open(sys.argv[1]); vs=src.streams.video[0]; w,h=vs.codec_context.width, vs.codec_context.height
if w>1280: h=int(h*1280/w)//2*2; w=1280
step=max(1,round(float(vs.average_rate)/25))
dst=av.open(sys.argv[2],"w"); s=dst.add_stream("libx264", rate=25); s.codec_context.width=w; s.codec_context.height=h
s.codec_context.pix_fmt="yuv420p"; s.codec_context.options={"crf":"28","preset":"slow"}
n=0
for i,fr in enumerate(src.decode(video=0)):
    if i%step: continue
    f2=fr.reformat(width=w,height=h,format="yuv420p"); f2.pts=n; f2.time_base=Fraction(1,25); n+=1
    for p in s.encode(f2): dst.mux(p)
for p in s.encode(): dst.mux(p)
dst.close()
